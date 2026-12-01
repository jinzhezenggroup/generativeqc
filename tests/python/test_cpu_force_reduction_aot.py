"""Check exact-size, ordered and transactional packaged CPU force reduction."""

import ctypes as ct
import os

import generativeqc._stationary_cpu as stationary
import numpy as np
import pytest
from generativeqc import Atom, Calculator, GridSpec, KsOptions, _native
from generativeqc._cpu_force_reduction import packaged_force_reduction
from generativeqc_compiler.method import resolve_method
from generativeqc_compiler.method.stationary_cpu_reduction import (
    CPU_FORCE_SOURCE_MAX,
    CPU_FORCE_SOURCE_MIN,
)
from generativeqc_compiler.method.stationary_gradient import (
    SCF_POINT_MODEL,
    StationaryGradientPlan,
    StationaryMeanField,
)

POINTER = ct.POINTER(ct.c_double)
CAPACITY = "generativeqc_cpu_force_reduction_capacity_v1"
REDUCE = "generativeqc_cpu_force_reduce_v1"


@pytest.fixture
def library() -> ct.CDLL:
    probe = os.environ.get("GQC_REDUCTION_TEST_LIBRARY")
    selected = ct.CDLL(probe) if probe else _native.load_library(device="cpu")
    if not hasattr(selected, REDUCE):
        pytest.skip("selected runtime does not package stationary CPU reductions")
    return selected


def native_bytes(library: ct.CDLL, atoms: int, arity: int) -> int:
    quote = getattr(library, CAPACITY)
    quote.argtypes = [ct.c_size_t, ct.c_size_t, ct.POINTER(ct.c_size_t)]
    quote.restype = ct.c_int
    size = ct.c_size_t()
    assert quote(atoms, arity, ct.byref(size)) == 0
    return size.value


def raw_reduce(
    library: ct.CDLL, sources: np.ndarray, output: np.ndarray, budget: int
) -> int:
    arity, atoms, _axes = sources.shape
    pointers = (POINTER * arity)(
        *(source.ctypes.data_as(POINTER) for source in sources)
    )
    reduce = getattr(library, REDUCE)
    reduce.argtypes = [
        ct.c_size_t,
        ct.c_size_t,
        ct.POINTER(POINTER),
        POINTER,
        ct.c_size_t,
        ct.c_size_t,
    ]
    reduce.restype = ct.c_int
    return reduce(
        atoms, arity, pointers, output.ctypes.data_as(POINTER), output.size, budget
    )


@pytest.mark.parametrize("atoms", [1, 8, 9, 67])
@pytest.mark.parametrize("arity", range(CPU_FORCE_SOURCE_MIN, CPU_FORCE_SOURCE_MAX + 1))
def test_bounded_tiles_preserve_fp64_order(
    library: ct.CDLL, atoms: int, arity: int
) -> None:
    source = np.random.default_rng(atoms * 100 + arity).uniform(
        -5.0, 5.0, (arity, atoms, 3)
    )
    source[:3, -1, 0] = [1e20, -1e20, 7.0]
    source[:, -1, 1] = -0.0
    expected = np.zeros((atoms, 3))
    for term in source:
        expected += term
    output = np.full_like(expected, 17.0)
    budget = native_bytes(library, atoms, arity)
    assert raw_reduce(library, source, output, budget - 1) != 0
    np.testing.assert_array_equal(output, 17.0)
    assert raw_reduce(library, source, output, budget) == 0
    assert output.tobytes() == expected.tobytes()


@pytest.mark.parametrize("invalid", ["overflow", "nonfinite"])
def test_late_tile_failure_preserves_entire_output(
    library: ct.CDLL, invalid: str
) -> None:
    atoms = 17
    arity = CPU_FORCE_SOURCE_MIN
    sources = np.ones((arity, atoms, 3))
    sources[:2, -1, -1] = np.finfo(np.float64).max if invalid == "overflow" else np.nan
    output = np.full((atoms, 3), 81.0)
    assert (
        raw_reduce(library, sources, output, native_bytes(library, atoms, arity)) != 0
    )
    np.testing.assert_array_equal(output, 81.0)


def test_wrapper_borrows_components_in_plan_order(library: ct.CDLL) -> None:
    atoms = 19
    plan = StationaryGradientPlan(
        resolve_method("PBE"), StationaryMeanField(SCF_POINT_MODEL)
    )
    names = plan.validate_source_coverage()
    arrays = {
        name: np.full((atoms, 3), number, dtype=np.float64)
        for number, name in enumerate(reversed(names))
    }
    arrays[names[0]][-1, :] = 1e20
    arrays[names[1]][-1, :] = -1e20
    expected = plan.reduce_diagnostic(arrays, atoms=atoms)
    assert packaged_force_reduction(plan, arrays, atoms, None, budget_bytes=1) is None
    exact = (
        native_bytes(library, atoms, len(names))
        + 3 * atoms * 8
        + len(names) * ct.sizeof(POINTER)
    )
    with pytest.raises(MemoryError, match="host reservation"):
        packaged_force_reduction(plan, arrays, atoms, library, budget_bytes=exact - 1)
    bound = packaged_force_reduction(plan, arrays, atoms, library, budget_bytes=exact)
    assert bound is not None
    assert bound.tobytes() == expected.tobytes()


def test_wrapper_rejects_unaligned_fp64_before_native_read(
    library: ct.CDLL, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan = StationaryGradientPlan(
        resolve_method("PBE"), StationaryMeanField(SCF_POINT_MODEL)
    )
    sources = plan.validate_source_coverage()
    unaligned = np.ndarray((1, 3), dtype=np.float64, buffer=bytearray(25), offset=1)
    assert unaligned.flags.c_contiguous and not unaligned.flags.aligned
    components = dict.fromkeys(sources, unaligned)

    def forbidden_native_read(*_args: object) -> None:
        pytest.fail("native reducer received an unaligned double pointer")

    monkeypatch.setattr(library, REDUCE, forbidden_native_read)
    with pytest.raises(ValueError, match="aligned"):
        packaged_force_reduction(plan, components, 1, library, budget_bytes=1 << 20)


def test_fitted_cpu_force_uses_packaged_sum(monkeypatch: pytest.MonkeyPatch) -> None:
    atoms = [("H", (0.13, 0.21, 0.0)), ("H", (0.0, 0.0, 1.5))]
    calculator = Calculator(
        method="pbe0-rks",
        device="cpu",
        density_fitting="auto",
        basis="sto-3g",
        auxiliary_basis="def2-svp",
        ks_options=KsOptions(
            grid=GridSpec(radial_points=12, angular_polar=4, angular_azimuth=8)
        ),
        energy_tolerance=1e-12,
        density_tolerance=1e-10,
    )
    if not hasattr(calculator._library, REDUCE):
        pytest.skip("selected runtime does not package stationary CPU reductions")
    with calculator.prepare_batch([atoms]) as batch:
        reference = batch.execute(strict=True, properties=("energy", "forces")).items[0]
        typed_atoms = [Atom.from_value(atom) for atom in atoms]
        with monkeypatch.context() as patch:
            patch.setattr(calculator._library, REDUCE, None)
            fallback, fallback_work = batch._public_dft_cpu_force(0, typed_atoms)
        assert fallback_work["force_reduction_route"] == "compatibility-tensor-jit"

        def forbid_runtime_tensor(*args: object, **kwargs: object) -> None:
            pytest.fail("fitted force attempted to JIT the final component sum")

        monkeypatch.setattr(stationary, "NativeTensorProgram", forbid_runtime_tensor)
        force, work = batch._public_dft_cpu_force(0, typed_atoms)
        assert work["force_reduction_route"] == "packaged-cpu-tensor"
        np.testing.assert_array_equal(force, fallback)
        np.testing.assert_allclose(force, reference.forces, rtol=0, atol=1e-8)
