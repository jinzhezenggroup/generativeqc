"""Native CPU Gamma-point periodic all-electron RKS PBE analytic Cauchy stress qualification (Issue #805 P3.2)."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import pytest
from generativeqc import Atom, Calculator, Cell
from generativeqc.periodic import KPointSampling, OccupationMetadata, StressConvention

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


def _diamond_primitive_cell() -> Cell:
    a = 3.5668 * ANGSTROM_TO_BOHR
    return Cell(
        atoms=[
            Atom("C", (0.0, 0.0, 0.0)),
            Atom("C", (0.25 * a, 0.25 * a, 0.25 * a)),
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


def _apply_homogeneous_strain(cell: Cell, eps: np.ndarray) -> Cell:
    transform = np.eye(3, dtype=np.float64) + eps
    new_lattice = cell.lattice_matrix @ transform.T
    new_positions = cell.positions @ transform.T
    return Cell(
        atoms=[
            Atom(atom.atomic_number, tuple(new_positions[idx]))
            for idx, atom in enumerate(cell.atoms)
        ],
        lattice=new_lattice,
        pbc=cell.pbc,
    )


def test_periodic_pbe_stress_capability_and_metadata_contract() -> None:
    calc = Calculator("pbe-rks", basis="sto-3g", device="cpu")
    pcaps = calc.capabilities.periodic
    assert pcaps.supported is True
    assert pcaps.supported_properties == frozenset({"energy", "forces", "stress"})
    assert pcaps.supported_backends == frozenset({"cpu"})

    cell = _h2_cubic_cell()
    res_stress = calc.singlepoint(cell, properties=("energy", "stress"))
    assert res_stress.converged is True
    assert res_stress.forces is None
    assert res_stress.stress is not None
    stress = np.asarray(res_stress.stress, dtype=np.float64)
    assert stress.shape == (3, 3)
    assert np.all(np.isfinite(stress))
    assert float(np.max(np.abs(stress - stress.T))) < 1.0e-12
    assert res_stress.periodic is not None
    assert res_stress.periodic.cell_identity == cell.cell_identity
    assert res_stress.periodic.kpoints == KPointSampling.gamma()
    assert res_stress.periodic.occupations == OccupationMetadata(
        scheme="fixed",
        electronic_temperature_k=0.0,
        objective="internal_energy",
    )
    assert res_stress.periodic.periodic_backend == "cpu"
    assert res_stress.periodic.stress_convention == StressConvention()

    # Combined energy + forces + stress matches stress-only result to machine precision.
    res_both = calc.singlepoint(cell, properties=("energy", "forces", "stress"))
    assert res_both.converged is True
    assert res_both.forces is not None
    assert res_both.stress is not None
    assert float(np.max(np.abs(res_both.stress - stress))) < 1.0e-12
    assert res_both.periodic is not None
    assert res_both.periodic.stress_convention == StressConvention()


@pytest.mark.parametrize(
    ("name", "cell_fn", "basis", "aux_basis", "components", "tol"),
    [
        (
            "h2_sto3g_etb",
            _h2_cubic_cell,
            "sto-3g",
            None,
            ((0, 0), (2, 2), (0, 2)),
            1.0e-7,
        ),
        (
            "h2_sto3g_jkfit",
            _h2_cubic_cell,
            "sto-3g",
            "def2-universal-jkfit",
            ((0, 0), (2, 2), (0, 2)),
            1.0e-7,
        ),
        (
            "h2_def2svp_jkfit",
            _h2_cubic_cell,
            "def2-svp",
            "def2-universal-jkfit",
            ((0, 0), (2, 2), (0, 2)),
            1.0e-7,
        ),
        (
            "triclinic_h2o_etb",
            _triclinic_h2o_cell,
            "sto-3g",
            None,
            ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)),
            1.0e-7,
        ),
        (
            "triclinic_h2o_jkfit",
            _triclinic_h2o_cell,
            "sto-3g",
            "def2-universal-jkfit",
            ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)),
            1.0e-7,
        ),
        (
            "lih_sto3g_jkfit",
            _lih_asymmetric_cell,
            "sto-3g",
            "def2-universal-jkfit",
            ((0, 0), (1, 1), (0, 1)),
            5.0e-7,
        ),
        (
            "diamond_c_sto3g_jkfit",
            _diamond_primitive_cell,
            "sto-3g",
            "def2-universal-jkfit",
            ((0, 0), (0, 1)),
            2.0e-6,
        ),
    ],
)
def test_periodic_pbe_rks_analytic_stress_matches_centered_finite_strain(
    name: str,
    cell_fn: Callable[[], Cell],
    basis: str,
    aux_basis: str | None,
    components: tuple[tuple[int, int], ...],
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

    res = calc.singlepoint(cell, properties=("energy", "stress"))
    assert res.converged is True
    assert res.stress is not None
    s_ana = np.asarray(res.stress, dtype=np.float64)
    assert s_ana.shape == (3, 3)
    assert np.all(np.isfinite(s_ana))
    assert float(np.max(np.abs(s_ana - s_ana.T))) < 1.0e-12

    h = 1.0e-5
    vol = cell.volume
    for a, b in components:
        eps = np.zeros((3, 3), dtype=np.float64)
        if a == b:
            eps[a, a] = h
        else:
            eps[a, b] = 0.5 * h
            eps[b, a] = 0.5 * h
        ep = calc.singlepoint(
            _apply_homogeneous_strain(cell, eps), properties=("energy",)
        ).energy
        em = calc.singlepoint(
            _apply_homogeneous_strain(cell, -eps), properties=("energy",)
        ).energy
        s_fd = (ep - em) / (2.0 * h * vol)
        err = abs(float(s_ana[a, b]) - s_fd)
        assert err < tol, (
            f"{name} ({a},{b}): ana={s_ana[a, b]:+.10f} vs fd={s_fd:+.10f} "
            f"(err={err:.3e}, tol={tol:.1e})"
        )


def test_periodic_pbe_rks_stress_physical_symmetries() -> None:
    """Verify translation, wrapping, unimodular invariance, and SO(3) tensor covariance."""
    base_cell = _triclinic_h2o_cell()
    calc = Calculator(
        "pbe-rks",
        basis="sto-3g",
        device="cpu",
        energy_tolerance=1.0e-11,
        density_tolerance=1.0e-9,
    )
    s_ref = np.asarray(
        calc.singlepoint(base_cell, properties=("energy", "stress")).stress,
        dtype=np.float64,
    )

    # 1. Rigid translation invariance.
    shift = np.array([1.7, -2.3, 0.9])
    translated = base_cell.with_positions(base_cell.positions + shift)
    s_trans = np.asarray(
        calc.singlepoint(translated, properties=("energy", "stress")).stress,
        dtype=np.float64,
    )
    assert float(np.max(np.abs(s_trans - s_ref))) < 1.0e-7

    # 2. Integer lattice wrapping invariance.
    lat = base_cell.lattice_matrix
    wrapped_pos = base_cell.positions.copy()
    wrapped_pos[0] += lat[0] - 2.0 * lat[1]
    wrapped_pos[2] += -lat[2] + lat[0]
    wrapped = base_cell.with_positions(wrapped_pos)
    s_wrap = np.asarray(
        calc.singlepoint(wrapped, properties=("energy", "stress")).stress,
        dtype=np.float64,
    )
    assert float(np.max(np.abs(s_wrap - s_ref))) < 1.0e-7

    # 3. Unimodular lattice-basis transform U with det(U) = +1.
    u = np.array([[1, 1, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float64)
    unimodular = base_cell.with_lattice(u @ lat)
    s_uni = np.asarray(
        calc.singlepoint(unimodular, properties=("energy", "stress")).stress,
        dtype=np.float64,
    )
    assert float(np.max(np.abs(s_uni - s_ref))) < 1.0e-7

    # 4. Proper 3-D rotation R in SO(3): sigma(R) = R sigma R^T.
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
    s_rot = np.asarray(
        calc.singlepoint(rotated, properties=("energy", "stress")).stress,
        dtype=np.float64,
    )
    expected_rot = rot @ s_ref @ rot.T
    assert float(np.max(np.abs(s_rot - expected_rot))) < 1.0e-7


def test_periodic_pbe_rks_large_supercell_virial_limit() -> None:
    """In a large box, V * sigma_zz approaches the molecular bond virial -F_{H2,z} * r_HH."""
    bond = 1.4
    atoms = [Atom("H", (0.0, 0.0, 0.0)), Atom("H", (0.0, 0.0, bond))]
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
    # dE/d(eps_zz) = (dE/dr_HH) * r_HH = -F_{1,z} * bond; transverse xx/yy vanish as V -> inf.
    mol_virial_zz = -float(f_mol[1, 2]) * bond

    cell_large = _h2_cubic_cell(14.0)
    res_large = calc.singlepoint(cell_large, properties=("energy", "stress"))
    s_large = np.asarray(res_large.stress, dtype=np.float64)
    vol = cell_large.volume
    assert abs(vol * float(s_large[2, 2]) - mol_virial_zz) < 5.0e-4
    assert abs(vol * float(s_large[0, 0])) < 5.0e-4
    assert abs(vol * float(s_large[1, 1])) < 5.0e-4
