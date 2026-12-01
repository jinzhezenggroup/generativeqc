"""Authenticate and independently check the CPU nuclear repulsion component."""

import ctypes as ct
from contextlib import closing

import numpy as np
import pytest
from generativeqc import Atom, Calculator, GridSpec, KsOptions
from generativeqc._ks_snapshot import NativeKsSnapshot
from generativeqc._native import STATUS_INVALID_ARGUMENT
from test_ecp import fixture

GRID = GridSpec(radial_points=12, angular_polar=4, angular_azimuth=8)
ATOMS = [
    ("H", (0.21, 0.15, 0.0)),
    ("H", (-0.13, 0.27, 1.46)),
    ("He", (1.14, 0.62, -0.77)),
]


def finite_difference(positions: np.ndarray, charges: np.ndarray) -> np.ndarray:
    """Differentiate a pair-energy oracle, not a second gradient formula."""
    lower, upper = np.tril_indices(len(charges), -1)

    def energy(geometry: np.ndarray) -> float:
        lengths = np.linalg.norm(geometry[lower] - geometry[upper], axis=1)
        return float(np.sum(charges[lower] * charges[upper] / lengths))

    step = 2e-5
    output = np.empty_like(positions)
    for coordinate in np.ndindex(positions.shape):
        motion = np.zeros_like(positions)
        motion[coordinate] = step
        output[coordinate] = (
            energy(positions + motion) - energy(positions - motion)
        ) / (2 * step)
    return output


def test_current_cpu_nuclear_gradient_is_signed_ordered_and_transactional() -> None:
    permutation = [2, 0, 1]
    positions = np.array([position for _, position in ATOMS])
    calculator = Calculator(
        method="pbe-rks",
        device="cpu",
        density_fitting="none",
        basis="sto-3g",
        ks_options=KsOptions(grid=GRID),
    )
    with calculator.prepare_batch(
        [ATOMS, [ATOMS[index] for index in permutation]], warm_start=True
    ) as batch:
        batch.execute(strict=True, properties=("energy",))
        with (
            closing(NativeKsSnapshot(batch, 0)) as first,
            closing(NativeKsSnapshot(batch, 1)) as second,
        ):
            gradient = first.cpu_nuclear_gradient(len(ATOMS))
            assert gradient is not None
            oracle = finite_difference(positions, np.array([1, 1, 2]))
            np.testing.assert_allclose(gradient, oracle, rtol=0, atol=4e-10)
            np.testing.assert_allclose(gradient.sum(axis=0), 0, rtol=0, atol=5e-16)
            np.testing.assert_allclose(
                second.cpu_nuclear_gradient(len(ATOMS)),
                gradient[permutation],
                rtol=0,
                atol=5e-16,
            )

            evaluate = (
                calculator._library.generativeqc_ks_snapshot_cpu_nuclear_gradient_v1
            )
            sentinel = np.full(gradient.size + 1, 741.0)
            values = sentinel.ctypes.data_as(ct.POINTER(ct.c_double))
            for count in (0, gradient.size - 1, gradient.size + 1):
                assert (
                    evaluate(batch._batch, first._handle, values, count)
                    == STATUS_INVALID_ARGUMENT
                )
                np.testing.assert_array_equal(sentinel, 741.0)
            batch.execute(strict=True, properties=("energy",))
            assert (
                evaluate(batch._batch, first._handle, values, gradient.size)
                == STATUS_INVALID_ARGUMENT
            )
            np.testing.assert_array_equal(sentinel, 741.0)
            with pytest.raises(ValueError, match="stale"):
                first.cpu_nuclear_gradient(len(ATOMS))


def test_cpu_nuclear_gradient_uses_effective_ecp_ionic_charges() -> None:
    atoms, basis, molecule = fixture()
    calculator = Calculator(
        method="pbe-rks",
        device="cpu",
        density_fitting="none",
        basis=basis,
        ks_options=KsOptions(grid=GRID),
    )
    with calculator.prepare_batch([atoms]) as batch:
        batch.execute(strict=True, properties=("energy",))
        with closing(NativeKsSnapshot(batch, 0)) as snapshot:
            gradient = snapshot.cpu_nuclear_gradient(len(atoms))
            assert gradient is not None
            charges = molecule.atom_charges()
            np.testing.assert_array_equal(charges, [1, 1])
            oracle = finite_difference(molecule.atom_coords(), charges)
            np.testing.assert_allclose(gradient, oracle, rtol=0, atol=1e-11)


def test_ordinary_fitted_cpu_compatibility_force_bypasses_nuclear_jit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from generativeqc import _stationary_cpu

    def forbid_nuclear_jit(*args: object, **kwargs: object) -> None:
        pytest.fail("prepared fitted CPU force must not generate a nuclear kernel")

    monkeypatch.setattr(_stationary_cpu, "_NuclearExecutor", forbid_nuclear_jit)
    calculator = Calculator(
        method="pbe0-rks",
        device="cpu",
        density_fitting="auto",
        basis="sto-3g",
        auxiliary_basis="def2-svp",
        ks_options=KsOptions(grid=GRID),
        energy_tolerance=1e-12,
        density_tolerance=1e-10,
    )
    with calculator.prepare_batch([ATOMS], warm_start=True) as batch:
        assert batch._native_dft_force_eligible(0)
        reference = batch.execute(strict=True, properties=("energy", "forces")).items[0]
        typed_atoms = [
            Atom(number, position)
            for number, (_, position) in zip((1, 1, 2), ATOMS, strict=True)
        ]
        force, work = batch._public_dft_cpu_force(0, typed_atoms)
        assert work["stationary_integral_derivative_route"] == "prepared-density-fitted"
        assert work["nuclear_gradient_route"] == "prepared-native-cpu"
        assert work["nuclear_pair_records"] == 3
        assert work["primitive_records"] == work["primitive_record_bound"] == 3
        np.testing.assert_allclose(force, reference.forces, rtol=0, atol=1e-8)
