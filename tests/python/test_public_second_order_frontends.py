"""Qualified native molecular HVPs compose through both public AD frontends."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from generativeqc import Calculator, KsOptions
from generativeqc.experimental import array_api as xp
from test_hessian_public_rks import GRID
from test_integral_autodiff_second import require_native_library  # noqa: F401

XYZ = np.array([[0.0, 0.0, -0.72], [0.0, 0.0, 0.72]])
VECTOR = np.array([[0.03, -0.02, -0.19], [-0.03, 0.02, 0.19]])

RAGGED_NUMBERS = ((1, 1), (1, 1, 1))
RAGGED_CHARGES = (0, 1)
RAGGED_WEIGHTS = (1.7, -0.4)
RAGGED_XYZ = (
    np.array([[0.0, 0.0, -0.7], [0.0, 0.0, 0.7]], dtype=np.float64),
    np.array(
        [[0.0, 0.9, 0.1], [-0.91, -0.65, 0.12], [0.92, -0.63, -0.1]],
        dtype=np.float64,
    ),
)
RAGGED_DIRECTIONS = (
    np.array([[0.15, 0.0, -0.17], [0.0, 0.1, 0.55]], dtype=np.float64),
    np.array(
        [[0.2, 0.02, 0.1], [-0.1, 0.0, 0.3], [0.12, -0.3, 0.05]],
        dtype=np.float64,
    ),
)
RAGGED_FD_STEP = 1e-4


def expected_product() -> np.ndarray:
    """Independently compose the two outer-chain Hessian terms and regularizer."""
    calculator = Calculator(
        method="lda-rks",
        basis="sto-3g",
        ks_options=KsOptions(grid=GRID),
        max_iterations=200,
        energy_tolerance=1e-13,
        density_tolerance=1e-11,
    )
    atoms = list(zip((1, 1), XYZ, strict=True))
    first = calculator.singlepoint(atoms, properties=("energy", "forces"))
    second = calculator.hessian_vector_product(atoms, VECTOR)
    gradient = -first.forces
    return (
        2 * first.energy * second.value
        + 2 * gradient * np.sum(gradient * VECTOR)
        + 0.4 * VECTOR
    )


def test_array_native_second_order_composition(tmp_path: Path) -> None:
    model = xp.MolecularModel(
        ("H", "H"),
        method="lda-rks",
        ks_options=KsOptions(grid=GRID),
        max_iterations=200,
        energy_tolerance=1e-13,
        density_tolerance=1e-11,
    )
    derivative = xp.grad(
        lambda r: xp.square(model(r)) + 0.2 * xp.sum(r * r), cache=tmp_path
    )
    try:
        _, actual = xp.jvp(derivative, (XYZ,), (VECTOR,), cache=tmp_path)
        np.testing.assert_allclose(actual, expected_product(), atol=3e-8)
    finally:
        derivative.close()


def test_torch_native_second_order_composition() -> None:
    torch = pytest.importorskip("torch")
    from generativeqc.torch import energy

    calculator = Calculator(
        method="lda-rks",
        basis="sto-3g",
        ks_options=KsOptions(grid=GRID),
        max_iterations=200,
        energy_tolerance=1e-13,
        density_tolerance=1e-11,
    )
    xyz = torch.tensor(XYZ, requires_grad=True)
    loss = energy(xyz, (1, 1), calculator).square() + 0.2 * xyz.square().sum()
    (gradient,) = torch.autograd.grad(loss, xyz, create_graph=True)
    (product,) = torch.autograd.grad(gradient, xyz, grad_outputs=torch.tensor(VECTOR))
    np.testing.assert_allclose(product.detach().numpy(), expected_product(), atol=3e-8)


def _ragged_composite_fd_oracle(
    calculator: Calculator,
    step: float = RAGGED_FD_STEP,
) -> tuple[np.ndarray, ...]:
    """Compute central finite differences of d(w_i E_i^2)/dR_i = -2 w_i E_i F_i."""
    expected: list[np.ndarray] = []
    for numbers, charge, weight, xyz, direction in zip(
        RAGGED_NUMBERS,
        RAGGED_CHARGES,
        RAGGED_WEIGHTS,
        RAGGED_XYZ,
        RAGGED_DIRECTIONS,
        strict=True,
    ):
        plus = calculator.singlepoint(
            list(zip(numbers, (xyz + step * direction).tolist(), strict=True)),
            charge=charge,
            properties=("energy", "forces"),
        )
        minus = calculator.singlepoint(
            list(zip(numbers, (xyz - step * direction).tolist(), strict=True)),
            charge=charge,
            properties=("energy", "forces"),
        )
        grad_plus = -2.0 * weight * plus.energy * plus.forces
        grad_minus = -2.0 * weight * minus.energy * minus.forces
        expected.append((grad_plus - grad_minus) / (2.0 * step))
    return tuple(expected)


def _ragged_torch_double_backward(
    torch: Any,
    batched_energy: Any,
    calculator: Calculator,
    directions: tuple[np.ndarray, ...],
    *,
    prepared_batch: Any = None,
) -> tuple[np.ndarray, ...]:
    """Run PyTorch double backward on the separable weighted squared-energy loss."""
    coordinates = tuple(
        torch.tensor(xyz, dtype=torch.float64, requires_grad=True) for xyz in RAGGED_XYZ
    )
    energies = batched_energy(
        coordinates,
        RAGGED_NUMBERS,
        calculator,
        charges=RAGGED_CHARGES,
        prepared_batch=prepared_batch,
    )
    weights = energies.new_tensor(RAGGED_WEIGHTS)
    loss = (weights * energies.square()).sum()
    gradients = torch.autograd.grad(loss, coordinates, create_graph=True)
    tangents = tuple(
        torch.tensor(direction, dtype=torch.float64) for direction in directions
    )
    products = torch.autograd.grad(gradients, coordinates, grad_outputs=tangents)
    return tuple(product.detach().numpy() for product in products)


def test_torch_native_ragged_batch_double_backward() -> None:
    """Ragged native PBE0 double backward matches central differences in both modes."""
    torch = pytest.importorskip("torch")
    from generativeqc.torch import batched_energy

    # Reuse one qualified Direct FP64 CPU calculator across one-shot, prepared,
    # and independent single-point finite-difference evaluations.
    calculator = Calculator(
        method="pbe0-rks",
        basis="sto-3g",
        device="cpu",
        precision="fp64",
        density_fitting="none",
        max_iterations=200,
        energy_tolerance=1e-13,
        density_tolerance=1e-11,
    )
    assert calculator.second_order_capabilities == frozenset(("hvp", "hessian"))

    expected = _ragged_composite_fd_oracle(calculator)
    zero_second = (RAGGED_DIRECTIONS[0], np.zeros_like(RAGGED_DIRECTIONS[1]))

    oneshot = _ragged_torch_double_backward(
        torch, batched_energy, calculator, RAGGED_DIRECTIONS
    )
    oneshot_zero = _ragged_torch_double_backward(
        torch, batched_energy, calculator, zero_second
    )

    systems = [
        list(zip(numbers, xyz.tolist(), strict=True))
        for numbers, xyz in zip(RAGGED_NUMBERS, RAGGED_XYZ, strict=True)
    ]
    with calculator.prepare_batch(systems, charges=RAGGED_CHARGES) as prepared:
        prepared_hvp = _ragged_torch_double_backward(
            torch,
            batched_energy,
            calculator,
            RAGGED_DIRECTIONS,
            prepared_batch=prepared,
        )
        prepared_zero = _ragged_torch_double_backward(
            torch,
            batched_energy,
            calculator,
            zero_second,
            prepared_batch=prepared,
        )

    for actual, decoupled in (
        (oneshot, oneshot_zero),
        (prepared_hvp, prepared_zero),
    ):
        for index, reference in enumerate(expected):
            np.testing.assert_allclose(actual[index], reference, atol=5e-8, rtol=0)
        # For a separable loss, zeroing the second tangent must yield an exact
        # zero HVP on the second system without altering the first system.
        np.testing.assert_array_equal(decoupled[1], np.zeros_like(RAGGED_XYZ[1]))
        np.testing.assert_allclose(decoupled[0], actual[0], atol=1e-12, rtol=0)

    for index in range(len(RAGGED_XYZ)):
        np.testing.assert_allclose(
            prepared_hvp[index], oneshot[index], atol=1e-10, rtol=0
        )


def test_torch_native_ragged_batch_rejects_unsupported_context() -> None:
    """An unqualified native calculator fails closed for ragged create_graph."""
    torch = pytest.importorskip("torch")
    from generativeqc.torch import batched_energy

    calculator = Calculator(method="rhf", basis="sto-3g", device="cpu")
    assert not calculator.second_order_capabilities

    systems = [
        list(zip(numbers, xyz.tolist(), strict=True))
        for numbers, xyz in zip(RAGGED_NUMBERS, RAGGED_XYZ, strict=True)
    ]
    with calculator.prepare_batch(systems, charges=RAGGED_CHARGES) as prepared:
        for prepared_batch in (None, prepared):
            coordinates = tuple(
                torch.tensor(xyz, dtype=torch.float64, requires_grad=True)
                for xyz in RAGGED_XYZ
            )
            energies = batched_energy(
                coordinates,
                RAGGED_NUMBERS,
                calculator,
                charges=RAGGED_CHARGES,
                prepared_batch=prepared_batch,
            )
            weights = energies.new_tensor(RAGGED_WEIGHTS)
            loss = (weights * energies.square()).sum()
            with pytest.raises(
                RuntimeError,
                match="higher-order derivatives are unsupported for this calculator context",
            ):
                torch.autograd.grad(loss, coordinates, create_graph=True)
