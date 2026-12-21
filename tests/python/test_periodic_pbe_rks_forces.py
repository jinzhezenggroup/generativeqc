"""Native CPU Gamma-point periodic all-electron RKS PBE analytic forces qualification (Issue #805 P3.1)."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import pytest
from generativeqc import Atom, Calculator, Cell
from generativeqc.periodic import KPointSampling, OccupationMetadata

if TYPE_CHECKING:
    from collections.abc import Callable

ANGSTROM_TO_BOHR = 1.0 / 0.529177210903


def _h2_cubic_cell(box_bohr: float = 8.0) -> Cell:
    return Cell(
        atoms=[Atom("H", (0.0, 0.0, 0.0)), Atom("H", (0.0, 0.0, 1.4))],
        lattice=np.eye(3) * box_bohr,
        pbc=(True, True, True),
    )


def _triclinic_h2o_cell() -> Cell:
    return Cell(
        atoms=[
            Atom("O", (1.0, 1.0, 1.0)),
            Atom("H", (2.43, 2.11, 1.0)),
            Atom("H", (-0.43, 2.11, 1.0)),
        ],
        lattice=np.array(
            [
                [9.0, 0.5, 0.2],
                [0.3, 8.5, 0.4],
                [0.1, 0.2, 9.2],
            ],
            dtype=np.float64,
        ),
        pbc=(True, True, True),
    )


def _lih_asymmetric_cell() -> Cell:
    a = 7.7
    return Cell(
        atoms=[Atom("Li", (0.0, 0.0, 0.0)), Atom("H", (3.95, 0.15, -0.10))],
        lattice=np.eye(3) * a,
        pbc=(True, True, True),
    )


def _distorted_diamond_cell() -> Cell:
    a = 3.5668 * ANGSTROM_TO_BOHR
    return Cell(
        atoms=[
            Atom("C", (0.0, 0.0, 0.0)),
            Atom("C", (0.27 * a, 0.24 * a, 0.25 * a)),
        ],
        lattice=np.array(
            [
                [0.0, 0.5 * a, 0.5 * a],
                [0.5 * a, 0.0, 0.5 * a],
                [0.5 * a, 0.5 * a, 0.0],
            ],
            dtype=np.float64,
        ),
        pbc=(True, True, True),
    )


def _centered_fd_forces(
    calc: Calculator,
    cell: Cell,
    *,
    atom_indices: tuple[int, ...] | None = None,
    step_bohr: float = 1.0e-4,
) -> np.ndarray:
    coords = np.asarray(cell.positions, dtype=np.float64)
    indices = tuple(range(len(coords))) if atom_indices is None else atom_indices
    fd = np.zeros((len(indices), 3), dtype=np.float64)
    for row, atom_idx in enumerate(indices):
        for axis in range(3):
            cp = coords.copy()
            cm = coords.copy()
            cp[atom_idx, axis] += step_bohr
            cm[atom_idx, axis] -= step_bohr
            ep = calc.singlepoint(
                cell.with_positions(cp), properties=("energy",)
            ).energy
            em = calc.singlepoint(
                cell.with_positions(cm), properties=("energy",)
            ).energy
            fd[row, axis] = -(ep - em) / (2.0 * step_bohr)
    return fd


def test_periodic_pbe_forces_capability_and_metadata() -> None:
    calc = Calculator("pbe-rks", basis="sto-3g", device="cpu")
    pcaps = calc.capabilities.periodic
    assert pcaps.supported is True
    assert pcaps.supported_properties == frozenset({"energy", "forces"})
    assert pcaps.supported_backends == frozenset({"cpu"})

    cell = _h2_cubic_cell()
    res = calc.singlepoint(cell, properties=("energy", "forces"))
    assert res.converged is True
    assert res.forces is not None
    forces = np.asarray(res.forces, dtype=np.float64)
    assert forces.shape == (2, 3)
    assert np.all(np.isfinite(forces))
    assert np.linalg.norm(np.sum(forces, axis=0)) < 1.0e-11
    assert res.stress is None
    assert res.periodic is not None
    assert res.periodic.cell_identity == cell.cell_identity
    assert res.periodic.kpoints == KPointSampling.gamma()
    assert res.periodic.occupations == OccupationMetadata(
        scheme="fixed",
        electronic_temperature_k=0.0,
        objective="internal_energy",
    )
    assert res.periodic.periodic_backend == "cpu"
    assert res.periodic.stress_convention is None

    # Stress and batch remain fail-closed.
    with pytest.raises(NotImplementedError):
        calc.singlepoint(cell, properties=("energy", "stress"))
    with pytest.raises(NotImplementedError):
        calc.prepare_batch([cell])


@pytest.mark.parametrize(
    ("name", "cell_fn", "basis", "aux_basis", "atom_indices", "tol"),
    [
        ("h2_sto3g_etb", _h2_cubic_cell, "sto-3g", None, (0, 1), 1.0e-5),
        (
            "h2_sto3g_jkfit",
            _h2_cubic_cell,
            "sto-3g",
            "def2-universal-jkfit",
            (0, 1),
            1.0e-5,
        ),
        (
            "h2_def2svp_jkfit",
            _h2_cubic_cell,
            "def2-svp",
            "def2-universal-jkfit",
            (0, 1),
            1.0e-5,
        ),
        ("triclinic_h2o_etb", _triclinic_h2o_cell, "sto-3g", None, (0, 1, 2), 1.5e-5),
        (
            "triclinic_h2o_jkfit",
            _triclinic_h2o_cell,
            "sto-3g",
            "def2-universal-jkfit",
            (0, 1, 2),
            1.5e-5,
        ),
        (
            "lih_sto3g_jkfit",
            _lih_asymmetric_cell,
            "sto-3g",
            "def2-universal-jkfit",
            (1,),
            2.0e-5,
        ),
        (
            "distorted_diamond_jkfit",
            _distorted_diamond_cell,
            "sto-3g",
            "def2-universal-jkfit",
            (1,),
            3.0e-5,
        ),
    ],
)
def test_periodic_pbe_rks_analytic_forces_match_centered_fd(
    name: str,
    cell_fn: Callable[[], Cell],
    basis: str,
    aux_basis: str | None,
    atom_indices: tuple[int, ...],
    tol: float,
) -> None:
    cell = cell_fn()
    kwargs: dict[str, object] = {
        "basis": basis,
        "device": "cpu",
        "energy_tolerance": 1.0e-11,
        "density_tolerance": 1.0e-9,
        "max_iterations": 100,
    }
    if aux_basis is not None:
        kwargs["density_fitting"] = True
        kwargs["auxiliary_basis"] = aux_basis
    calc = Calculator("pbe-rks", **kwargs)

    res = calc.singlepoint(cell, properties=("energy", "forces"))
    assert res.converged is True
    assert res.forces is not None
    f_ana = np.asarray(res.forces, dtype=np.float64)
    assert f_ana.shape == (len(cell.atoms), 3)
    assert np.all(np.isfinite(f_ana))

    # Translational neutrality: sum_I F_I = 0.
    net_force = np.linalg.norm(np.sum(f_ana, axis=0))
    assert net_force < 1.0e-11, f"{name}: net force {net_force:.3e} exceeds 1e-11"

    f_fd = _centered_fd_forces(calc, cell, atom_indices=atom_indices)
    f_ana_subset = f_ana[list(atom_indices)]
    max_err = float(np.max(np.abs(f_ana_subset - f_fd)))
    assert max_err < tol, (
        f"{name}: max|F_ana - F_fd|={max_err:.3e} exceeds {tol:.1e}\n"
        f"F_ana={f_ana_subset}\nF_fd={f_fd}"
    )


def test_periodic_pbe_rks_force_physical_symmetries() -> None:
    """Verify translation, wrapping, unimodular lattice transform, and SO(3) covariance."""
    base_cell = _triclinic_h2o_cell()
    calc = Calculator(
        "pbe-rks",
        basis="sto-3g",
        device="cpu",
        energy_tolerance=1.0e-11,
        density_tolerance=1.0e-9,
    )
    f_ref = np.asarray(
        calc.singlepoint(base_cell, properties=("energy", "forces")).forces,
        dtype=np.float64,
    )

    # 1. Rigid translation invariance.
    shift = np.array([1.7, -2.3, 0.9])
    translated = base_cell.with_positions(base_cell.positions + shift)
    f_trans = np.asarray(
        calc.singlepoint(translated, properties=("energy", "forces")).forces,
        dtype=np.float64,
    )
    assert float(np.max(np.abs(f_trans - f_ref))) < 1.0e-5

    # 2. Integer lattice wrapping invariance.
    lat = base_cell.lattice_matrix
    wrapped_pos = base_cell.positions.copy()
    wrapped_pos[0] += lat[0] - 2.0 * lat[1]
    wrapped_pos[2] += -lat[2] + lat[0]
    wrapped = base_cell.with_positions(wrapped_pos)
    f_wrap = np.asarray(
        calc.singlepoint(wrapped, properties=("energy", "forces")).forces,
        dtype=np.float64,
    )
    assert float(np.max(np.abs(f_wrap - f_ref))) < 1.0e-5

    # 3. Unimodular lattice-basis transform U with det(U) = +1.
    u = np.array([[1, 1, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float64)
    unimodular = base_cell.with_lattice(u @ lat)
    f_uni = np.asarray(
        calc.singlepoint(unimodular, properties=("energy", "forces")).forces,
        dtype=np.float64,
    )
    assert float(np.max(np.abs(f_uni - f_ref))) < 1.0e-5

    # 4. Proper 3-D rotation R in SO(3): F(R r) = R F(r).
    theta = 0.73
    phi = -0.41
    rz = np.array(
        [
            [math.cos(theta), -math.sin(theta), 0.0],
            [math.sin(theta), math.cos(theta), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    rx = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, math.cos(phi), -math.sin(phi)],
            [0.0, math.sin(phi), math.cos(phi)],
        ]
    )
    rot = rz @ rx
    rotated = Cell(
        atoms=[
            Atom(a.atomic_number, tuple(rot @ np.asarray(a.position)))
            for a in base_cell.atoms
        ],
        lattice=lat @ rot.T,
        pbc=(True, True, True),
    )
    f_rot = np.asarray(
        calc.singlepoint(rotated, properties=("energy", "forces")).forces,
        dtype=np.float64,
    )
    expected_rot = f_ref @ rot.T
    assert float(np.max(np.abs(f_rot - expected_rot))) < 1.0e-5


def test_periodic_pbe_rks_forces_converge_to_molecular_in_large_supercell() -> None:
    atoms = [Atom("H", (0.0, 0.0, 0.0)), Atom("H", (0.0, 0.0, 1.4))]
    calc = Calculator(
        "pbe-rks",
        basis="sto-3g",
        device="cpu",
        energy_tolerance=1.0e-11,
        density_tolerance=1.0e-9,
    )
    f_mol = np.asarray(
        calc.singlepoint(atoms, properties=("energy", "forces")).forces,
        dtype=np.float64,
    )
    f_small = np.asarray(
        calc.singlepoint(_h2_cubic_cell(8.0), properties=("energy", "forces")).forces,
        dtype=np.float64,
    )
    f_large = np.asarray(
        calc.singlepoint(_h2_cubic_cell(14.0), properties=("energy", "forces")).forces,
        dtype=np.float64,
    )
    err_small = float(np.max(np.abs(f_small - f_mol)))
    err_large = float(np.max(np.abs(f_large - f_mol)))
    assert err_large < err_small
    assert err_large < 5.0e-4
