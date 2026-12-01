"""Qualification of the prepared CPU semilocal compatibility source."""

import ctypes as ct
from pathlib import Path
from typing import Any

import generativeqc._stationary_cpu as stationary
import numpy as np
import pytest
from generativeqc import Atom, Calculator, GridSpec, KsOptions, _native
from generativeqc._cpu_force_resources import CPU_FORCE_HOST_CAP
from generativeqc._dft_gradient import StationaryKsState
from generativeqc._snapshot_grid_wire import NativeSnapshotGrid
from generativeqc_compiler.dft import NativeAO

SYMBOL = "generativeqc_ks_snapshot_cpu_semilocal_compat_gradient_v1"


@pytest.mark.parametrize(
    "method,spin,prepared_supported",
    [
        ("lda-rks", 0, True),
        ("pbe0-rks", 0, True),
        ("b3lyp-rks", 0, True),
        ("r2scan-uks", 1, True),
        ("libxc:GGA_X_APBE", 0, True),
        ("libxc:LDA_C_VWN_4", 0, False),
    ],
)
def test_cpu_semilocal_components_and_complete_force(
    method: str,
    spin: int,
    prepared_supported: bool,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Compare all three sources with the reference and the total with fresh SCF."""
    positions = np.array([[0.0, 0.0, 0.0], [0.15, 0.13, 1.5], [1.8, -0.1, -0.3]])[
        : 2 + spin
    ]
    direction = np.array(
        [[0.06, 0.10, 0.12], [0.11, -0.16, -0.13], [0.04, 0.09, -0.11]]
    )[: 2 + spin]

    def atoms(geometry: np.ndarray) -> list[tuple[str, tuple[float, ...]]]:
        return [("H", tuple(point)) for point in geometry]

    calc = Calculator(
        method=method,
        basis="sto-3g",
        device="cpu",
        density_fitting="none",
        ks_options=KsOptions(
            grid=GridSpec(radial_points=12, angular_polar=4, angular_azimuth=8)
        ),
        energy_tolerance=1e-13,
        density_tolerance=1e-11,
        max_iterations=240,
    )
    if not hasattr(calc._library, SYMBOL):
        pytest.skip("CPU library lacks the prepared semilocal compatibility source")
    atom_list = atoms(positions)

    def forbidden_geometry(*args: Any, **kwargs: Any) -> None:
        pytest.fail("the prepared semilocal force attempted Python geometry")

    with (
        calc.prepare_batch([atom_list], multiplicities=[spin + 1]) as batch,
        NativeAO(atom_list, basis="sto-3g", multiplicity=spin + 1) as basis,
    ):
        batch.execute(strict=True, properties=("energy",))
        state = StationaryKsState.from_native(batch, basis)
        source = state._source
        try:
            with monkeypatch.context() as patch:
                if prepared_supported:
                    patch.setattr(
                        stationary, "_accumulate_compat_semilocal", forbidden_geometry
                    )
                force, work = batch._public_dft_cpu_force(
                    0, [Atom.from_value(atom) for atom in atom_list]
                )
            compact = source.cpu_semilocal_compat_gradient(
                64, work["host_inventory"]["xc_tiles"]
            )
            if not prepared_supported:
                assert work["semilocal_derivative_route"] == "compatibility"
                assert compact is None
            else:
                assert work["semilocal_derivative_route"] == "prepared-cpu-xc"
                assert (
                    0
                    < work["semilocal_native_numeric_bytes"]
                    <= work["host_inventory"]["xc_tiles"]
                )
                assert compact is not None
            with monkeypatch.context() as patch:
                patch.setattr(calc._library, SYMBOL, None)
                fallback = stationary.complete_rks_gradient_diagnostic(
                    state,
                    basis,
                    cache=tmp_path,
                    execution="native",
                    tile_points=64,
                    max_host_bytes=CPU_FORCE_HOST_CAP,
                )
            assert fallback.work["semilocal_derivative_route"] == "compatibility"
            np.testing.assert_allclose(force, -fallback.gradient, atol=2e-9, rtol=0)
            if compact is not None:
                for name, values in zip(
                    ("xc_ao", "xc_grid", "xc_weight"), compact[0], strict=True
                ):
                    np.testing.assert_allclose(
                        values, fallback.components[name], atol=2e-9, rtol=0
                    )
                if method == "lda-rks":
                    _check_transaction(batch, source, compact[1])
        finally:
            source.close()

    step = 1e-4
    energies = []
    for sign in (-1, 1):
        with calc.prepare_batch(
            [atoms(positions + sign * step * direction)], multiplicities=[spin + 1]
        ) as displaced:
            energies.append(
                displaced.execute(strict=True, properties=("energy",)).items[0].energy
            )
    np.testing.assert_allclose(
        (energies[1] - energies[0]) / (2 * step),
        -np.vdot(force, direction),
        atol=2e-7,
        rtol=0,
    )


def _check_transaction(batch: Any, source: Any, receipt: int) -> None:
    """Only the exact live source and a sufficient lease can publish bytes."""
    evaluate = getattr(source._library, SYMBOL)
    values = np.full(9 * source.metadata[3], 2.0, dtype=np.float64)
    capacity = ct.c_uint64(3)
    owned = receipt - (2 * values.nbytes + 8)

    def evaluate_into(count: int, budget: int) -> int:
        return evaluate(
            source._batch._batch,
            source._handle,
            64,
            values.ctypes.data_as(ct.POINTER(ct.c_double)),
            count,
            budget,
            ct.byref(capacity),
        )

    assert evaluate_into(values.size - 1, owned) == _native.STATUS_INVALID_ARGUMENT
    assert evaluate_into(values.size, owned - 1) == _native.STATUS_OUT_OF_MEMORY
    with pytest.raises(MemoryError):
        source.cpu_semilocal_compat_gradient(64, receipt - 1)
    batch.execute(strict=True, properties=("energy",))
    assert evaluate_into(values.size, owned) != _native.STATUS_SUCCESS
    np.testing.assert_array_equal(values, 2.0)
    assert capacity.value == 3


def test_cpu_scalar_ecp_uses_native_xc_without_copying_grid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Scalar ECP changes the integral provider, not the native XC owner."""
    from test_ecp import fixture
    from test_ecp_public_cpu import calculator

    atoms, basis, molecule = fixture(spin=0, representation="spherical")
    calc = calculator(basis, basis_representation="spherical")
    public_atoms = [Atom.from_value(atom) for atom in atoms]

    def forbidden_grid(*args: Any, **kwargs: Any) -> None:
        pytest.fail("the prepared scalar ECP XC route copied the complete grid")

    with calc.prepare_batch(
        [atoms], charges=[molecule.charge], multiplicities=[molecule.spin + 1]
    ) as batch:
        batch.execute(strict=True, properties=("energy",))
        with monkeypatch.context() as patch:
            patch.setattr(NativeSnapshotGrid, "materialize", forbidden_grid)
            patch.setattr(
                calc._library, "generativeqc_ks_snapshot_copy_v1", forbidden_grid
            )
            prepared, receipt = batch._public_dft_cpu_force(0, public_atoms)
        with monkeypatch.context() as patch:
            patch.setattr(calc._library, SYMBOL, None)
            fallback, fallback_receipt = batch._public_dft_cpu_force(0, public_atoms)
    assert receipt["semilocal_derivative_route"] == "prepared-cpu-xc"
    assert receipt["snapshot_primary_grid_materialization_bytes"] == 0
    assert fallback_receipt["semilocal_derivative_route"] == "compatibility"
    np.testing.assert_allclose(prepared, fallback, rtol=0.0, atol=2e-9)
