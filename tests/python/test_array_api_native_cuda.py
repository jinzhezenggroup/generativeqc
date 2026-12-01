"""CUDA planning without a device, and separately opted-in Slurm execution."""

import os
import weakref
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from generativeqc.experimental import array_api as xp
from generativeqc_compiler.common.cuda_target import cuda_target_info
from generativeqc_compiler.tensor.cuda_emit import emit_cuda
from generativeqc_compiler.tensor.cuda_plan import plan_cuda


def _require_slurm_gpu() -> None:
    assert os.environ.get("SLURM_JOB_ID"), "real GPU tests must run through srun"
    assert os.environ.get("SLURMD_NODENAME") in {
        f"{prefix}{number}" for prefix in ("n", "node") for number in range(1, 6)
    }


@pytest.mark.parametrize("dtype", (np.float32, np.float64))
def test_cuda_derivative_plans_and_missing_toolchain_fail_closed(
    dtype: object, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from generativeqc import profiles
    from generativeqc_compiler.tensor import interpreter

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("CUDA fell back to a CPU oracle")

    monkeypatch.setattr(interpreter, "execute", forbidden)
    monkeypatch.setattr(profiles, "find_nvcc", lambda: None)
    compiled = xp.compile(
        lambda values: xp.sum(values * values),
        backend="cuda",
        cache=tmp_path,
        cuda_arch="sm_80",
    )
    transformed = xp.value_and_grad(compiled)
    values = np.asarray([0.2, 0.7, 1.4], dtype=dtype)
    program = transformed.lower(values)
    plan = plan_cuda(program, cuda_target_info("sm_120"))
    assert set(plan.program.outputs) == {"output", "bar_values"}
    assert emit_cuda(plan)
    with pytest.raises(RuntimeError, match="NVCC"):
        transformed(values)
    assert transformed.compilation_info()["native_executables"] == 0
    with pytest.raises(ValueError, match="work budget"):
        xp.value_and_grad(compiled, max_work=0)(values)


@pytest.mark.skipif(
    os.environ.get("GENERATIVEQC_ARRAY_API_CUDA_TEST") != "1",
    reason="requires explicit allowed-node Slurm GPU allocation",
)
@pytest.mark.parametrize("dtype", (np.float32, np.float64))
def test_slurm_native_cuda_primal_and_derivative(
    dtype: object, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from generativeqc_compiler.tensor import autodiff, interpreter

    _require_slurm_gpu()

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("native CUDA delegated to reference execution/AD")

    monkeypatch.setattr(interpreter, "execute", forbidden)
    monkeypatch.setattr(autodiff, "jvp", forbidden)
    monkeypatch.setattr(autodiff, "vjp", forbidden)
    compiled = xp.compile(
        lambda values: xp.sum(xp.exp(-values * values)),
        backend="cuda",
        cache=tmp_path,
        cuda_arch=os.environ.get("GENERATIVEQC_TENSOR_ARCH"),
    )
    values = np.asarray([0.2, 0.7, 1.4], dtype=dtype)
    expected = np.exp(-values * values)
    transformed = xp.value_and_grad(compiled)
    try:
        value, gradient = transformed(values)
        tolerance = 2e-6 if dtype == np.float32 else 2e-13
        np.testing.assert_allclose(
            value, np.sum(expected), rtol=tolerance, atol=tolerance
        )
        np.testing.assert_allclose(
            gradient, -2 * values * expected, rtol=tolerance, atol=tolerance
        )
        assert transformed.compilation_info()["native_executables"] == 1
    finally:
        transformed.close()
        compiled.close()


def _join(left: Any, right: Any) -> Any:
    joined = xp.concat((left, right[:, :0], right, left), axis=-1)
    return xp.stack((joined, joined), axis=-1)


def test_join_cuda_budget_and_no_toolchain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from generativeqc import profiles

    inputs = (np.ones((2, 2)), np.ones((2, 1)))
    options = {"backend": "cuda", "cuda_arch": "sm_80", "cache": tmp_path}
    compiled = xp.compile(_join, **options)
    plan = plan_cuda(compiled.lower(*inputs), cuda_target_info("sm_80"))
    assert plan.estimated_flops == 0
    assert plan.semantic_traffic["host_to_device_bytes"] == sum(
        value.nbytes for value in inputs
    )
    assert plan.semantic_traffic["device_to_host_bytes"] == 2 * 5 * 2 * 8
    assert emit_cuda(plan)

    def forbidden() -> None:
        pytest.fail("resource rejection reached toolchain discovery")

    monkeypatch.setattr(profiles, "find_nvcc", forbidden)
    with pytest.raises(ValueError, match="work budget"):
        xp.compile(_join, max_work=1, **options)(*inputs)
    with pytest.raises(ValueError, match="node budget"):
        xp.compile(_join, max_nodes=1, **options)(*inputs)
    with pytest.raises(ValueError, match="budget"):
        xp.compile(_join, max_bytes=1, **options)(*inputs)
    monkeypatch.setattr(profiles, "find_nvcc", lambda: None)
    with pytest.raises(RuntimeError, match="NVCC"):
        compiled(*inputs)
    compiled.close()


@pytest.mark.skipif(
    os.environ.get("GENERATIVEQC_ARRAY_API_CUDA_TEST") != "1",
    reason="requires explicit allowed-node Slurm GPU allocation",
)
@pytest.mark.parametrize(
    "left_dtype,right_dtype",
    (("float32", "float32"), ("float64", "float64"), ("float32", "float64")),
)
def test_slurm_cuda_joins_and_adjoint(
    left_dtype: str,
    right_dtype: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from generativeqc_compiler.tensor import autodiff, interpreter

    _require_slurm_gpu()

    def forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail("native CUDA join delegated to a reference oracle")

    monkeypatch.setattr(interpreter, "execute", forbidden)
    monkeypatch.setattr(autodiff, "jvp", forbidden)
    monkeypatch.setattr(autodiff, "vjp", forbidden)
    options = {
        "backend": "cuda",
        "cuda_arch": os.environ.get("GENERATIVEQC_TENSOR_ARCH"),
        "cache": tmp_path,
    }
    left = np.array([[-0.0, 2.0], [3.0, 4.0]], dtype=left_dtype)
    right = np.array([[1 + 2.0**-30], [-0.0]], dtype=right_dtype)
    direction = (left / 2, -right * 2)
    expected = np.repeat(
        np.concatenate((left, right, left), axis=1)[:, :, None], 2, axis=2
    )
    expected_tangent = np.repeat(
        np.concatenate((direction[0], direction[1], direction[0]), axis=1)[:, :, None],
        2,
        axis=2,
    )

    compiled = xp.compile(_join, **options)
    try:
        for actual in (compiled(left, right), compiled(left, right)):
            assert actual.dtype == expected.dtype
            np.testing.assert_array_equal(actual, expected)
            np.testing.assert_array_equal(np.signbit(actual), np.signbit(expected))
        assert compiled.compilation_info()["native_executables"] == 1
        empty = compiled(left[:0], right[:0])
        assert empty.shape == (0, 5, 2) and empty.dtype == expected.dtype
    finally:
        compiled.close()
    value, tangent = xp.jvp(_join, (left, right), direction, **options)
    np.testing.assert_array_equal(value, expected)
    np.testing.assert_array_equal(tangent, expected_tangent)
    seed = np.arange(20, dtype=expected.dtype).reshape(expected.shape)
    _, pullback = xp.vjp(_join, left, right, **options)
    try:
        bar_left, bar_right = pullback(seed)
    finally:
        pullback.close()
    folded = seed.sum(axis=-1)
    assert bar_left.dtype == left.dtype and bar_right.dtype == right.dtype
    np.testing.assert_array_equal(bar_left, folded[:, :2] + folded[:, 3:])
    np.testing.assert_array_equal(bar_right, folded[:, 2:3])
    np.testing.assert_allclose(
        np.vdot(tangent, seed),
        np.vdot(direction[0], bar_left) + np.vdot(direction[1], bar_right),
        rtol=2e-7,
    )


@pytest.mark.skipif(
    os.environ.get("GENERATIVEQC_ARRAY_API_DLPACK_TEST") != "1",
    reason="requires CuPy and an explicit allowed-node Slurm GPU allocation",
)
def test_slurm_dlpack_resident_same_device_stream_and_lifetime(tmp_path: Path) -> None:
    import cupy as cp
    from generativeqc.profiles import find_nvcc
    from generativeqc_compiler.common.cuda_adapter import CudaCompilerAdapter
    from generativeqc_compiler.tensor.cuda_resident import (
        PreparedResident,
        compile_resident,
    )

    _require_slurm_gpu()
    nvcc = find_nvcc()
    assert nvcc is not None
    target = cuda_target_info(os.environ["GENERATIVEQC_TENSOR_ARCH"])
    expression = xp.compile(lambda array: xp.concat((array, array), axis=-1))
    program = expression.lower(np.empty((2, 3), dtype=np.float64))
    expression.close()
    plan = plan_cuda(program, target)
    artifact = compile_resident(plan, CudaCompilerAdapter(nvcc, target), tmp_path)
    source_stream = cp.cuda.Stream(non_blocking=True)
    receiver_stream = cp.cuda.Stream(non_blocking=True)

    class Producer:
        """Export on the writer stream even when called on the receiver stream."""

        def __init__(self, storage: Any) -> None:
            self.storage = storage
            self.streams: list[int | None] = []

        def __dlpack_device__(self) -> tuple[int, int]:
            return self.storage.__dlpack_device__()

        def __dlpack__(self, *, stream: int | None = None, **kwargs: Any) -> Any:
            self.streams.append(stream)
            with source_stream:
                return self.storage.__dlpack__(stream=stream, **kwargs)

    with PreparedResident(plan, artifact) as resident:
        with source_stream:
            storage = cp.empty((2, 3), dtype=cp.float64)
            storage.fill(4.5)
        producer = Producer(storage)
        producer_lifetime = weakref.ref(producer)
        with receiver_stream:
            xp.upload_cuda_dlpack(resident, "array", producer)
        assert producer.streams == [receiver_stream.ptr]
        # The producer may mutate or die after the synchronous staging copy.
        with source_stream:
            storage.fill(-10.0)
        del producer, storage
        assert producer_lifetime() is None
        assert resident.transfers["h2d_bytes"] == 0
        assert resident.transfers["d2d_input_bytes"] == 48
        outputs, _ = resident.run()
        lease = outputs["output"]
        np.testing.assert_array_equal(lease.to_host(), np.full((2, 6), 4.5))

        with pytest.raises(xp.DLPackInteropError, match="resident CUDA device"):
            xp.upload_cuda_dlpack(resident, "array", np.zeros((2, 3)))
        with pytest.raises(xp.DLPackInteropError, match="float64"):
            xp.upload_cuda_dlpack(resident, "array", cp.zeros((2, 3), dtype=cp.float32))
        with pytest.raises(xp.DLPackInteropError, match="C-contiguous"):
            xp.upload_cuda_dlpack(resident, "array", cp.zeros((2, 6))[:, ::2])
        assert resident.transfers["d2d_input_bytes"] == 48
        np.testing.assert_array_equal(lease.to_host(), np.full((2, 6), 4.5))
        xp.upload_cuda_dlpack(resident, "array", cp.full((2, 3), cp.nan))
        with pytest.raises(RuntimeError, match="stale"):
            lease.to_host()
        with pytest.raises(RuntimeError, match="non-finite"):
            resident.run()
    with pytest.raises(RuntimeError, match="closed"):
        xp.upload_cuda_dlpack(resident, "array", cp.zeros((2, 3)))
