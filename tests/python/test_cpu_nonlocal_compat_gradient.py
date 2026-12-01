"""Independent CPU force and publication gates for the prepared VV10 source."""

import ctypes as ct
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from generativeqc import Atom, Calculator, GridSpec, KsOptions, _native
from generativeqc._cpu_force_resources import (
    CPU_DF_FORCE_PRIMITIVE_CAP,
    CPU_FORCE_HOST_CAP,
    CPU_MIXED_DF_INTEGRAL_TERMS,
)
from generativeqc._dft_gradient import StationaryKsState
from generativeqc._snapshot_grid_wire import NativeSnapshotGrid
from generativeqc._stationary_cpu import (
    FixedDensityNonlocalCorrelation,
    complete_rks_gradient_diagnostic,
)
from generativeqc_compiler.dft import NativeAO

SYMBOL = "generativeqc_ks_snapshot_cpu_nonlocal_compat_gradient_v1"


def test_cpu_vv10_force_falls_back_under_explicit_nonlocal_cap() -> None:
    """The pair provider fits, but the prepared force stage does not."""
    atoms = [("H", (0.0, 0.0, 0.0)), ("H", (0.15, 0.13, 1.5))]
    cap = 128 << 10
    grid = GridSpec(radial_points=12, angular_polar=4, angular_azimuth=8)

    def force(memory_budget: int) -> tuple[np.ndarray, dict[str, Any]]:
        calc = Calculator(
            method="wb97m-v-rks",
            basis="sto-3g",
            ks_options=KsOptions(grid=grid, nonlocal_memory_budget_bytes=memory_budget),
            energy_tolerance=1e-13,
            density_tolerance=1e-11,
            max_iterations=240,
        )
        if not hasattr(calc._library, SYMBOL):
            pytest.skip("CPU library lacks prepared VV10 compatibility sources")
        with calc.prepare_batch([atoms]) as batch:
            batch.execute(strict=True, properties=("energy",))
            return batch._public_dft_cpu_force(
                0, [Atom.from_value(atom) for atom in atoms]
            )

    expected, prepared = force(16 << 20)
    actual, bounded = force(cap)
    assert prepared["nonlocal_derivative_route"] == "prepared-cpu-vv10"
    assert prepared["nonlocal_native_numeric_bytes"] > cap
    assert bounded["host_inventory"]["nonlocal_force"] > cap
    assert bounded["nonlocal_derivative_route"] == "compatibility"
    np.testing.assert_allclose(actual, expected, atol=2e-9, rtol=0)


@pytest.mark.parametrize(
    "spin,separate_grid,fitted", ((0, False, False), (1, True, False), (0, True, True))
)
def test_cpu_vv10_components_and_complete_force(
    spin: int,
    separate_grid: bool,
    fitted: bool,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Compare each source with the old traversal and the sum with fresh SCF."""
    positions = np.array([[0.0, 0.0, 0.0], [0.15, 0.13, 1.5], [1.8, -0.1, -0.3]])[
        : 2 + spin
    ]
    direction = np.array(
        [[0.06, 0.10, 0.12], [0.11, -0.16, -0.13], [0.04, 0.09, -0.11]]
    )[: 2 + spin]

    def atoms(geometry: np.ndarray) -> list[tuple[str, tuple[float, ...]]]:
        return [("H", tuple(point)) for point in geometry]

    grid = GridSpec(radial_points=12, angular_polar=4, angular_azimuth=8)
    options = KsOptions(
        grid=grid,
        nonlocal_grid=(
            GridSpec(radial_points=10, angular_polar=5, angular_azimuth=10)
            if separate_grid
            else None
        ),
    )
    calc = Calculator(
        method="wb97m-v-uks" if spin else "wb97m-v-rks",
        basis="sto-3g",
        device="cpu",
        density_fitting="auto" if fitted else "none",
        auxiliary_basis="def2-svp" if fitted else None,
        ks_options=options,
        energy_tolerance=1e-13,
        density_tolerance=1e-11,
        max_iterations=240,
    )
    if not hasattr(calc._library, SYMBOL):
        pytest.skip("CPU library lacks prepared VV10 compatibility sources")
    atom_list = atoms(positions)
    public_atoms = [Atom.from_value(atom) for atom in atom_list]

    def forbidden_geometry(*args: Any, **kwargs: Any) -> None:
        pytest.fail("the prepared VV10 force attempted Python geometry orchestration")

    with (
        calc.prepare_batch([atom_list], multiplicities=[spin + 1]) as batch,
        NativeAO(atom_list, basis="sto-3g", multiplicity=spin + 1) as basis,
    ):
        batch.execute(strict=True, properties=("energy",))
        state = StationaryKsState.from_native(batch, basis)
        source = state._source
        try:
            with monkeypatch.context() as patch:
                patch.setattr(
                    FixedDensityNonlocalCorrelation, "geometry", forbidden_geometry
                )
                patch.setattr(NativeSnapshotGrid, "materialize", forbidden_geometry)
                patch.setattr(
                    calc._library,
                    "generativeqc_ks_snapshot_copy_v1",
                    forbidden_geometry,
                )
                force, work = batch._public_dft_cpu_force(0, public_atoms)
            assert work["nonlocal_derivative_route"] == "prepared-cpu-vv10"
            assert (
                0
                < work["nonlocal_native_numeric_bytes"]
                <= work["host_inventory"]["nonlocal_force"]
            )
            assert (
                0
                < work["nonlocal_native_pair_evaluations"]
                <= len(source.nonlocal_grid.points) ** 2
            )
            assert (source.nonlocal_grid is not source.grid) is separate_grid
            compact = source.cpu_nonlocal_compat_gradient(
                64, work["host_inventory"]["nonlocal_force"]
            )
            assert compact is not None

            with monkeypatch.context() as patch:
                patch.setattr(calc._library, SYMBOL, None)
                fallback = complete_rks_gradient_diagnostic(
                    state,
                    basis,
                    cache=tmp_path,
                    execution="native",
                    tile_points=64,
                    max_host_bytes=CPU_FORCE_HOST_CAP,
                    integral_terms=CPU_MIXED_DF_INTEGRAL_TERMS if fitted else 32,
                    max_primitive_records=CPU_DF_FORCE_PRIMITIVE_CAP
                    if fitted
                    else 2_000_000,
                )
            assert fallback.work["nonlocal_derivative_route"] == "compatibility"
            np.testing.assert_allclose(force, -fallback.gradient, atol=2e-9, rtol=0)
            for name, value in zip(
                ("nonlocal_ao", "nonlocal_grid", "nonlocal_weight"),
                compact[0],
                strict=True,
            ):
                np.testing.assert_allclose(
                    value, fallback.components[name], atol=2e-10, rtol=0
                )

            if not spin:
                _check_transaction(batch, source)
        finally:
            source.close()

    step = 1e-4
    energies = []
    for sign in (-1, 1):
        displaced = atoms(positions + sign * step * direction)
        with calc.prepare_batch([displaced], multiplicities=[spin + 1]) as candidate:
            energies.append(
                candidate.execute(strict=True, properties=("energy",)).items[0].energy
            )
    np.testing.assert_allclose(
        (energies[1] - energies[0]) / (2 * step),
        -np.vdot(force, direction),
        atol=2e-7,
        rtol=0,
    )


def _check_transaction(batch: Any, source: Any) -> None:
    """A bad extent, an exhausted lease and a replay leave both buffers alone."""
    evaluate = getattr(source._library, SYMBOL)
    values = np.full(9 * source.metadata[3], 2.0, dtype=np.float64)
    receipt = np.full(2, 3, dtype=np.uint64)

    def evaluate_into(count: int, budget: int) -> int:
        return evaluate(
            source._batch._batch,
            source._handle,
            64,
            values.ctypes.data_as(ct.POINTER(ct.c_double)),
            count,
            budget,
            receipt.ctypes.data_as(ct.POINTER(ct.c_uint64)),
            receipt.size,
        )

    assert evaluate_into(values.size - 1, 16 << 20) == _native.STATUS_INVALID_ARGUMENT
    assert evaluate_into(values.size, 1) == _native.STATUS_OUT_OF_MEMORY
    batch.execute(strict=True, properties=("energy",))
    assert evaluate_into(values.size, 16 << 20) != _native.STATUS_SUCCESS
    np.testing.assert_array_equal(values, 2.0)
    np.testing.assert_array_equal(receipt, 3)
