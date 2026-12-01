"""Real-device qualification for final CUDA RHF HVP/Hessian assembly."""

from __future__ import annotations

import ctypes as ct
import os
import shutil
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest
from generativeqc_compiler.common.cuda_adapter import CudaCompilerAdapter
from generativeqc_compiler.common.cuda_target import cuda_target_info

from tools.generativeqc_hessian import (
    NativeRHFState,
    rhf_hessian,
    rhf_hvp,
    rhf_hvp_many,
)
from tools.generativeqc_hessian.device_assembly import (
    CudaHessianAccumulator,
    CudaHVPAccumulator,
    compile_hvp_assembly,
)
from tools.generativeqc_posthf.sources import NativeSource
from tools.generativeqc_validation.hessian_fixtures import fixture_inputs

pytestmark = pytest.mark.skipif(
    os.environ.get("GENERATIVEQC_RESPONSE_CUDA_TEST") != "1",
    reason="explicit real-GPU qualification",
)


@pytest.fixture(scope="module")
def compiler() -> CudaCompilerAdapter:
    assert os.environ.get("SLURM_JOB_ID"), "real GPU tests require Slurm"
    nvcc = shutil.which("nvcc")
    assert nvcc, "selected CUDA qualification needs nvcc on PATH"
    return CudaCompilerAdapter(
        Path(nvcc),
        cuda_target_info(os.environ.get("GENERATIVEQC_TEST_CUDA_ARCH", "sm_120")),
    )


@pytest.fixture(scope="module")
def h2_case() -> object:
    with NativeSource(**fixture_inputs("h2")) as source:
        state = NativeRHFState.from_source(source)
        vector = np.random.default_rng(1802).normal(size=(state.nat, 3))
        vector /= np.linalg.norm(vector)
        yield state, vector


@pytest.mark.skipif(
    os.environ.get("GENERATIVEQC_LARGE_CAPACITY_TESTS") != "1",
    reason="set GENERATIVEQC_LARGE_CAPACITY_TESTS=1 for the large HVP CUDA probe",
)
def test_large_hvp_assembly_respects_pair_and_byte_budgets(
    compiler: CudaCompilerAdapter, tmp_path: Path
) -> None:
    """Check large vector arithmetic and independent work/arena admissions."""
    artifact = compile_hvp_assembly(compiler, tmp_path)
    natoms = 4097
    pairs = natoms * (natoms - 1) // 2
    # Result, coordinates, and direction have three components each.
    budget = 10 * natoms * ct.sizeof(ct.c_double) + ct.sizeof(ct.c_int)
    with pytest.raises(MemoryError):
        CudaHVPAccumulator(artifact, natoms=natoms, budget_bytes=budget - 1)
    with pytest.raises(ValueError, match="compact uint32 atom index"):
        CudaHVPAccumulator(artifact, natoms=2**32 + 1)

    coords = np.zeros((natoms, 3))
    coords[:, 0] = np.arange(natoms)
    charges = np.zeros(natoms)
    charged_atoms = [0, 1, natoms - 2, natoms - 1]
    charges[charged_atoms] = [1.0, 2.0, 3.0, 4.0]
    direction = np.zeros_like(coords)
    direction[charged_atoms] = np.arange(12).reshape(4, 3) / 10

    # The independent Coulomb pair Hessian on the x axis is diag(2,-1,-1)/r^3.
    expected = np.zeros_like(coords)
    for first, second in combinations(charged_atoms, 2):
        factor = charges[first] * charges[second] / (second - first) ** 3
        pair = factor * (direction[first] - direction[second]) * [2, -1, -1]
        expected[first] += pair
        expected[second] -= pair

    with CudaHVPAccumulator(
        artifact, natoms=natoms, budget_bytes=budget, max_nuclear_pairs=pairs - 1
    ) as refused:
        with pytest.raises(ValueError, match="max_nuclear_pairs"):
            refused.reset_nuclear(coords, charges, direction)
        assert refused.diagnostics["h2d_bytes"] == 0

    with (
        CudaHVPAccumulator(
            artifact, natoms=natoms, budget_bytes=budget, max_nuclear_pairs=pairs
        ) as source,
        CudaHVPAccumulator(artifact, natoms=natoms, budget_bytes=budget) as owner,
    ):
        assert owner.diagnostics["owned_device_bytes"] == budget
        source.reset_nuclear(coords, charges, direction)
        owner.reset_nuclear(coords, charges, direction)
        np.testing.assert_allclose(source.finish(), expected, rtol=1e-13, atol=1e-13)
        pointer, count = source.device_output()
        assert count == 3 * natoms
        owner.add_device(pointer, coefficient=0.5)
        with pytest.raises(ValueError, match="compact HVP mapping"):
            owner.scatter_device(pointer, [0], [2**32 + natoms - 1])
        owner.scatter_device(pointer, [0, 1, 2], [natoms - 1], coefficient=0.25)
        expected_combined = 1.5 * expected
        expected_combined[-1] += 0.25 * expected[0]
        np.testing.assert_allclose(
            owner.finish(), expected_combined, rtol=1e-13, atol=1e-13
        )


@pytest.mark.skipif(
    os.environ.get("GENERATIVEQC_LARGE_CAPACITY_TESTS") != "1",
    reason="set GENERATIVEQC_LARGE_CAPACITY_TESTS=1 for the wide matrix CUDA probe",
)
def test_large_hessian_assembly_uses_requested_byte_budget(
    compiler: CudaCompilerAdapter, tmp_path: Path
) -> None:
    artifact = compile_hvp_assembly(compiler, tmp_path)
    target = artifact.metadata["identity"]["target"]
    old_limit = 12_288
    with pytest.raises(MemoryError):
        CudaHessianAccumulator(artifact, coordinates=old_limit + 1, budget_bytes=1)
    largest_extent = ct.c_size_t(-1).value
    with pytest.raises(ValueError, match="native size_t"):
        CudaHessianAccumulator(artifact, coordinates=largest_extent + 1)

    # Use a narrow rectangular matrix to cross either native dimension
    # boundary without requiring a gigabyte-scale CI allocation.
    lib = ct.CDLL(str(artifact.library))
    create = lib.generativeqc_hessian_assembly_create_v1
    reset = lib.generativeqc_hessian_assembly_reset_v1
    download = lib.generativeqc_hessian_assembly_download_v1
    destroy = lib.generativeqc_hessian_assembly_destroy_v1
    tail = [ct.c_char_p, ct.c_size_t]
    create.argtypes = (
        [ct.c_int] * 3 + [ct.c_size_t] * 3 + [ct.POINTER(ct.c_void_p), *tail]
    )
    reset.argtypes = [ct.c_void_p, *tail]
    download.argtypes = [ct.c_void_p, ct.POINTER(ct.c_double), ct.c_size_t, *tail]
    destroy.argtypes = [ct.c_void_p]
    destroy.restype = None
    handle = ct.c_void_p()
    detail = ct.create_string_buffer(512)
    device = (0, target["compute_capability_major"], target["compute_capability_minor"])
    status = (ct.byref(handle), detail, len(detail))
    assert create(*device, largest_extent, 2, largest_extent, *status) == 1
    assert not handle
    for rows, columns in ((old_limit + 1, 2), (2, old_limit + 1)):
        count = rows * columns
        budget = count * ct.sizeof(ct.c_double) + ct.sizeof(ct.c_int)
        assert create(*device, rows, columns, budget - 1, *status) == 7
        assert not handle
        assert create(*device, rows, columns, budget, *status) == 0, detail.value
        try:
            assert reset(handle, detail, len(detail)) == 0, detail.value
            output = np.full((rows, columns), np.nan)
            pointer = output.ctypes.data_as(ct.POINTER(ct.c_double))
            assert download(handle, pointer, count, detail, len(detail)) == 0, (
                detail.value
            )
            np.testing.assert_array_equal(output, np.zeros_like(output))
        finally:
            destroy(handle)


def _cuda_kwargs(compiler: CudaCompilerAdapter) -> dict[str, object]:
    return {
        "jk_backend": "cuda",
        "response_execution": "cuda-resident",
        "second_backend": "cuda",
        "second_compiler": compiler,
        "relaxation_backend": "cuda",
        "relaxation_compiler": compiler,
        "assembly_backend": "cuda",
    }


def test_scalar_hvp_final_assembly_publishes_only_final_vector(
    h2_case: tuple[NativeRHFState, np.ndarray],
    compiler: CudaCompilerAdapter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state, vector = h2_case
    expected = rhf_hvp(state, vector)

    def forbidden(*args: object, **kwargs: object) -> object:
        raise AssertionError("CUDA final assembly substituted a host HVP component")

    monkeypatch.setattr("tools.generativeqc_hessian.hvp.nuclear_hvp", forbidden)
    monkeypatch.setattr(
        "tools.generativeqc_hessian.hvp.provider_hvp_components", forbidden
    )

    actual = rhf_hvp(state, vector, **_cuda_kwargs(compiler))
    np.testing.assert_allclose(actual.value, expected.value, atol=1e-9, rtol=4e-10)
    assert all(value is None for value in actual.components.values())
    diagnostic = actual.diagnostics
    assert diagnostic["final_assembly_backend"] == "cuda-device-resident"
    assert diagnostic["published_component_bytes"] == 0
    assert diagnostic["second_integral_provider"]["result_tile_downloads"] == 0
    assert diagnostic["second_integral_provider"]["device_result_consumptions"] > 0
    assert diagnostic["relaxation_provider"]["host_output_published"] is False
    assert diagnostic["final_assembly"]["d2h_bytes"] == actual.value.nbytes


@pytest.mark.parametrize("strategy", ("sequential", "blocked", "recycled"))
def test_block_hvp_final_assembly_keeps_components_on_device(
    h2_case: tuple[NativeRHFState, np.ndarray],
    compiler: CudaCompilerAdapter,
    strategy: str,
) -> None:
    state, vector = h2_case
    directions = np.stack((vector, -0.37 * vector))
    expected = rhf_hvp_many(state, directions, strategy=strategy)
    actual = rhf_hvp_many(
        state,
        directions,
        strategy=strategy,
        **_cuda_kwargs(compiler),
    )
    assert actual.values is not None
    np.testing.assert_allclose(actual.values, expected.values, atol=1e-9, rtol=4e-10)
    assert all(value is None for value in actual.components.values())
    diagnostic = actual.diagnostics
    assert diagnostic["assembly_backend"] == "cuda"
    assert diagnostic["published_component_bytes"] == 0
    assert diagnostic["published_hvp_bytes"] == actual.values.nbytes
    assert len(diagnostic["final_assembly"]) == len(directions)
    assert all(
        item["d2h_bytes"] == actual.values[0].nbytes
        for item in diagnostic["final_assembly"]
    )
    assert all(
        item["result_tile_downloads"] == 0 and item["device_result_consumptions"] > 0
        for item in diagnostic["second_integral_provider"]
    )
    assert all(
        item["host_output_published"] is False
        for item in diagnostic["relaxation_provider"]
    )


def test_full_hessian_downloads_matrix_once_without_host_hvp_columns(
    h2_case: tuple[NativeRHFState, np.ndarray],
    compiler: CudaCompilerAdapter,
) -> None:
    state, _ = h2_case
    expected = rhf_hessian(state, block_size=2, strategy="recycled")
    actual = rhf_hessian(
        state,
        block_size=2,
        strategy="recycled",
        **_cuda_kwargs(compiler),
    )
    np.testing.assert_allclose(actual.matrix, expected.matrix, atol=1e-9, rtol=4e-10)
    diagnostic = actual.diagnostics
    assert diagnostic["assembly_backend"] == "cuda"
    assert diagnostic["intermediate_hvp_host_publication"] is False
    assert diagnostic["final_matrix_downloads"] == 1
    assert diagnostic["matrix_device_assembly"]["d2h_bytes"] == actual.matrix.nbytes
    assert diagnostic["matrix_device_assembly"]["column_copies"] == 3 * state.nat
    assert diagnostic["raw_symmetry_error"] < 2e-9
    assert all(
        block["diagnostics"]["published_hvp_bytes"] == 0
        and block["diagnostics"]["published_component_bytes"] == 0
        for block in diagnostic["blocks"]
    )
