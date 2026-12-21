"""Scientific qualification for native periodic CPU GFN2-xTB Cauchy stress (P1.3)."""

from __future__ import annotations

import numpy as np
import pytest
from generativeqc import Atom, Calculator, Cell
from generativeqc.periodic import StressConvention


def _distorted_lif_cell() -> Cell:
    a = 7.60
    lattice = np.array(
        [
            [0.0, 0.5 * a, 0.5 * a],
            [0.5 * a, 0.0, 0.5 * a],
            [0.5 * a, 0.5 * a, 0.0],
        ],
        dtype=np.float64,
    )
    return Cell(
        atoms=[
            ("Li", (0.05, -0.08, 0.03)),
            ("F", (0.5 * a - 0.07, 0.5 * a + 0.06, 0.5 * a - 0.04)),
        ],
        lattice=lattice,
    )


def _distorted_diamond_c_cell() -> Cell:
    a = 6.74
    lattice = np.array(
        [
            [0.0, 0.5 * a, 0.5 * a],
            [0.5 * a, 0.0, 0.5 * a],
            [0.5 * a, 0.5 * a, 0.0],
        ],
        dtype=np.float64,
    )
    return Cell(
        atoms=[
            ("C", (0.04, -0.03, 0.05)),
            ("C", (0.25 * a - 0.06, 0.25 * a + 0.07, 0.25 * a - 0.02)),
        ],
        lattice=lattice,
    )


def _triclinic_h2o_cell() -> Cell:
    lattice = np.array(
        [
            [9.40, 0.65, -0.30],
            [0.45, 8.90, 0.55],
            [-0.35, 0.40, 9.75],
        ],
        dtype=np.float64,
    )
    return Cell(
        atoms=[
            ("O", (1.10, 0.85, 0.90)),
            ("H", (1.22, 2.31, 1.98)),
            ("H", (1.03, -0.52, 2.07)),
        ],
        lattice=lattice,
    )


def _wigner_seitz_boundary_cell() -> Cell:
    lattice = np.diag([8.20, 8.40, 8.60]).astype(np.float64)
    return Cell(
        atoms=[
            ("Li", (0.0, 0.0, 0.0)),
            ("F", (4.09, 0.15, -0.10)),
        ],
        lattice=lattice,
    )


def _single_atom_sc_ne_cell() -> Cell:
    """Single-atom simple-cubic Ne cell: zero inter-atom pairs, 100% same-atom
    periodic self-image virials (repulsion, CN, H0/S/D/Q, ES2, AES2, D4 2B+ATM)."""
    lattice = np.array(
        [
            [5.80, 0.25, -0.10],
            [0.15, 6.10, 0.20],
            [-0.12, 0.18, 5.95],
        ],
        dtype=np.float64,
    )
    return Cell(atoms=[("Ne", (0.3, -0.2, 0.5))], lattice=lattice)


def _apply_homogeneous_strain(cell: Cell, eps: np.ndarray) -> Cell:
    """Apply A' = A @ (I + eps^T) and R' = R @ (I + eps^T) preserving fractional coords."""
    deformation = np.eye(3, dtype=np.float64) + eps.T
    new_lattice = cell.lattice_matrix @ deformation
    new_positions = cell.positions @ deformation
    return cell.with_lattice(new_lattice).with_positions(new_positions)


def _centered_fd_stress(
    calc: Calculator, cell: Cell, step: float = 1.0e-5
) -> np.ndarray:
    """Compute all 9 entries of (1 / V) * dE / d(eps_ab) by centered finite strain."""
    vol = cell.volume
    fd_stress = np.zeros((3, 3), dtype=np.float64)
    for a in range(3):
        for b in range(3):
            eps_p = np.zeros((3, 3), dtype=np.float64)
            eps_m = np.zeros((3, 3), dtype=np.float64)
            eps_p[a, b] = step
            eps_m[a, b] = -step
            e_p = calc.singlepoint(
                _apply_homogeneous_strain(cell, eps_p), properties=("energy",)
            ).energy
            e_m = calc.singlepoint(
                _apply_homogeneous_strain(cell, eps_m), properties=("energy",)
            ).energy
            fd_stress[a, b] = (e_p - e_m) / (2.0 * step * vol)
    return fd_stress


@pytest.mark.parametrize(
    ("fixture_name", "cell"),
    [
        ("ionic_distorted_LiF", _distorted_lif_cell()),
        ("covalent_distorted_diamond_C", _distorted_diamond_c_cell()),
        ("triclinic_polar_H2O", _triclinic_h2o_cell()),
        ("wigner_seitz_boundary_LiF", _wigner_seitz_boundary_cell()),
        ("single_atom_self_image_Ne", _single_atom_sc_ne_cell()),
    ],
)
def test_periodic_gfn2_analytic_stress_matches_reconverged_fd(
    fixture_name: str, cell: Cell
) -> None:
    calc = Calculator(
        "gfn2-xtb",
        device="cpu",
        energy_tolerance=1.0e-12,
        density_tolerance=1.0e-10,
    )
    res = calc.singlepoint(cell, properties=("energy", "forces", "stress"))
    assert res.converged
    assert res.forces is not None
    assert res.stress is not None
    assert res.stress.shape == (3, 3)
    assert res.periodic is not None
    assert res.periodic.stress_convention == StressConvention()

    # Energy + stress without forces matches identically.
    res_es = calc.singlepoint(cell, properties=("energy", "stress"))
    assert res_es.forces is None
    assert res_es.stress is not None
    np.testing.assert_allclose(res_es.energy, res.energy, rtol=0.0, atol=1.0e-13)
    np.testing.assert_allclose(res_es.stress, res.stress, rtol=0.0, atol=1.0e-13)

    # Energy + forces without stress leaves stress and stress_convention unset.
    res_ef = calc.singlepoint(cell, properties=("energy", "forces"))
    assert res_ef.forces is not None
    assert res_ef.stress is None
    assert res_ef.periodic is not None
    assert res_ef.periodic.stress_convention is None
    np.testing.assert_allclose(res_ef.forces, res.forces, rtol=0.0, atol=1.0e-13)

    # Raw Cauchy stress must be symmetric by rotational invariance without post-hoc symmetrization.
    np.testing.assert_allclose(res.stress, res.stress.T, rtol=0.0, atol=1.0e-11)

    # Nonzero stress tensor is actively exercised.
    assert float(np.max(np.abs(res.stress))) > 1.0e-5, fixture_name

    # Exact parity against reconverged centered finite-strain derivatives across all 9 components.
    fd_stress = _centered_fd_stress(calc, cell, step=1.0e-5)
    np.testing.assert_allclose(
        res.stress,
        fd_stress,
        atol=1.0e-6,
        rtol=1.0e-5,
        err_msg=f"Analytic vs finite-strain FD stress mismatch for {fixture_name}",
    )


def test_periodic_gfn2_hydrostatic_pressure_matches_dE_dV() -> None:
    calc = Calculator(
        "gfn2-xtb",
        device="cpu",
        energy_tolerance=1.0e-12,
        density_tolerance=1.0e-10,
    )
    cell = _triclinic_h2o_cell()
    res = calc.singlepoint(cell, properties=("energy", "stress"))
    assert res.stress is not None
    analytic_pressure = -float(np.trace(res.stress)) / 3.0

    eta = 1.0e-5
    c_p = _apply_homogeneous_strain(cell, eta * np.eye(3))
    c_m = _apply_homogeneous_strain(cell, -eta * np.eye(3))
    e_p = calc.singlepoint(c_p, properties=("energy",)).energy
    e_m = calc.singlepoint(c_m, properties=("energy",)).energy
    fd_pressure = -(e_p - e_m) / (c_p.volume - c_m.volume)
    assert abs(analytic_pressure - fd_pressure) < 1.0e-6


def test_periodic_gfn2_stress_invariances_and_rotation_equivariance() -> None:
    calc = Calculator(
        "gfn2-xtb",
        device="cpu",
        energy_tolerance=1.0e-12,
        density_tolerance=1.0e-10,
    )
    cell = _triclinic_h2o_cell()
    base = calc.singlepoint(cell, properties=("energy", "stress"))
    assert base.stress is not None

    # 1. Rigid translation invariance.
    translated = cell.with_positions(cell.positions + np.array([1.7, -2.3, 0.9]))
    res_t = calc.singlepoint(translated, properties=("energy", "stress"))
    assert res_t.stress is not None
    np.testing.assert_allclose(res_t.stress, base.stress, rtol=0.0, atol=1.0e-11)

    # 2. Lattice-image wrapping invariance.
    shifted_pos = cell.positions.copy()
    shifted_pos[1] += cell.lattice_matrix[0] - cell.lattice_matrix[2]
    res_img = calc.singlepoint(
        cell.with_positions(shifted_pos), properties=("energy", "stress")
    )
    assert res_img.stress is not None
    np.testing.assert_allclose(res_img.stress, base.stress, rtol=0.0, atol=1.0e-11)

    # 3. Unimodular lattice transformation invariance (det U = +1).
    u_mat = np.array([[1, 1, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float64)
    res_u = calc.singlepoint(
        cell.with_lattice(u_mat @ cell.lattice_matrix), properties=("energy", "stress")
    )
    assert res_u.stress is not None
    np.testing.assert_allclose(res_u.stress, base.stress, rtol=0.0, atol=1.0e-10)

    # 4. Global 3-D rotation equivariance: sigma' = R @ sigma @ R^T.
    theta = 0.63
    phi = -0.41
    rz = np.array(
        [
            [np.cos(theta), -np.sin(theta), 0.0],
            [np.sin(theta), np.cos(theta), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    rx = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, np.cos(phi), -np.sin(phi)],
            [0.0, np.sin(phi), np.cos(phi)],
        ],
        dtype=np.float64,
    )
    rot = rz @ rx
    rotated = cell.with_lattice(cell.lattice_matrix @ rot.T).with_positions(
        cell.positions @ rot.T
    )
    res_rot = calc.singlepoint(rotated, properties=("energy", "stress"))
    assert res_rot.stress is not None
    np.testing.assert_allclose(
        res_rot.stress, rot @ base.stress @ rot.T, rtol=0.0, atol=1.0e-10
    )


def test_periodic_gfn2_batch_stress_parity_and_molecular_fail_closed() -> None:
    calc = Calculator(
        "gfn2-xtb",
        device="cpu",
        energy_tolerance=1.0e-12,
        density_tolerance=1.0e-10,
    )
    cells = [_distorted_lif_cell(), _triclinic_h2o_cell()]
    refs = [
        calc.singlepoint(c, properties=("energy", "forces", "stress")) for c in cells
    ]

    with calc.prepare_batch(cells, warm_start=True) as batch:
        batch_res = batch.execute(properties=("energy", "forces", "stress"))
        assert len(batch_res.items) == 2
        for item, ref in zip(batch_res.items, refs, strict=True):
            assert item.succeeded
            assert item.converged
            assert item.forces is not None
            assert item.stress is not None
            assert item.periodic is not None
            assert item.periodic.stress_convention == StressConvention()
            np.testing.assert_allclose(item.energy, ref.energy, rtol=0.0, atol=1.0e-12)
            np.testing.assert_allclose(item.forces, ref.forces, rtol=0.0, atol=1.0e-12)
            np.testing.assert_allclose(item.stress, ref.stress, rtol=0.0, atol=1.0e-12)

        # Energy-only batch replay leaves stress and stress_convention unset.
        batch_e = batch.execute(properties=("energy",))
        for item in batch_e.items:
            assert item.succeeded
            assert item.forces is None
            assert item.stress is None
            assert item.periodic is not None
            assert item.periodic.stress_convention is None

    # Finite molecular systems fail closed when stress is requested.
    h2 = [Atom(1, (0.0, 0.0, 0.0)), Atom(1, (0.0, 0.0, 1.4))]
    with pytest.raises(ValueError, match="stress"):
        calc.singlepoint(h2, properties=("energy", "stress"))
    with (
        calc.prepare_batch([h2]) as mol_batch,
        pytest.raises(ValueError, match="stress"),
    ):
        mol_batch.execute(properties=("energy", "stress"))
