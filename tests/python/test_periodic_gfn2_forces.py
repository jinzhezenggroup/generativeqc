"""Scientific qualification for native periodic CPU GFN2-xTB analytic forces (P1.2)."""

from __future__ import annotations

import numpy as np
import pytest
from generativeqc import Atom, Calculator, Cell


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
            Atom("Li", (0.05, -0.08, 0.03)),
            Atom("F", (0.5 * a - 0.07, 0.5 * a + 0.06, 0.5 * a - 0.04)),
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
            Atom("C", (0.04, -0.03, 0.05)),
            Atom("C", (0.25 * a - 0.06, 0.25 * a + 0.07, 0.25 * a - 0.02)),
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
            Atom("O", (1.10, 0.85, 0.90)),
            Atom("H", (1.22, 2.31, 1.98)),
            Atom("H", (1.03, -0.52, 2.07)),
        ],
        lattice=lattice,
    )


def _wigner_seitz_boundary_cell() -> Cell:
    """Fixture with an atom pair near the Wigner-Seitz zone face (dx ~ L/2) so
    smooth Wigner-Seitz weight gradients are actively exercised."""
    lattice = np.diag([8.20, 8.40, 8.60]).astype(np.float64)
    return Cell(
        atoms=[
            Atom("Li", (0.0, 0.0, 0.0)),
            Atom("F", (4.09, 0.15, -0.10)),
        ],
        lattice=lattice,
    )


def _centered_fd_forces(
    calc: Calculator, cell: Cell, step: float = 1.0e-4
) -> np.ndarray:
    pos0 = cell.positions.copy()
    nat = pos0.shape[0]
    fd_forces = np.zeros((nat, 3), dtype=np.float64)
    for atom_idx in range(nat):
        for axis in range(3):
            pos_p = pos0.copy()
            pos_m = pos0.copy()
            pos_p[atom_idx, axis] += step
            pos_m[atom_idx, axis] -= step
            e_p = calc.singlepoint(
                cell.with_positions(pos_p), properties=("energy",)
            ).energy
            e_m = calc.singlepoint(
                cell.with_positions(pos_m), properties=("energy",)
            ).energy
            fd_forces[atom_idx, axis] = -(e_p - e_m) / (2.0 * step)
    return fd_forces


@pytest.mark.parametrize(
    ("fixture_name", "cell"),
    [
        ("ionic_distorted_LiF", _distorted_lif_cell()),
        ("covalent_distorted_diamond_C", _distorted_diamond_c_cell()),
        ("triclinic_H2O", _triclinic_h2o_cell()),
        ("wigner_seitz_boundary_LiF", _wigner_seitz_boundary_cell()),
    ],
)
def test_periodic_gfn2_analytic_forces_match_reconverged_fd(
    fixture_name: str, cell: Cell
) -> None:
    calc = Calculator(
        "gfn2-xtb",
        device="cpu",
        energy_tolerance=1.0e-12,
        density_tolerance=1.0e-10,
    )
    res = calc.singlepoint(cell, properties=("energy", "forces"))
    assert res.converged
    assert res.forces is not None
    assert res.forces.shape == (len(cell.atoms), 3)
    assert res.stress is None
    assert res.periodic is not None

    # Default singlepoint(cell) also returns forces now that CPU GFN2 admits them.
    res_default = calc.singlepoint(cell)
    assert res_default.forces is not None
    np.testing.assert_allclose(res_default.forces, res.forces, atol=1.0e-13)

    # Translational force neutrality: sum_A F_A == 0.
    net_force = np.sum(res.forces, axis=0)
    np.testing.assert_allclose(net_force, np.zeros(3), atol=1.0e-10)

    # Nonzero forces are actively tested.
    assert float(np.max(np.abs(res.forces))) > 1.0e-3, fixture_name

    # Exact agreement with centered finite differences (reconverged SCC at every displacement).
    fd_forces = _centered_fd_forces(calc, cell, step=1.0e-4)
    max_err = float(np.max(np.abs(res.forces - fd_forces)))
    assert max_err < 1.0e-6, (
        f"{fixture_name}: analytic vs FD force max error {max_err:.3e} Eh/Bohr\n"
        f"analytic:\n{res.forces}\nfd:\n{fd_forces}"
    )


def test_periodic_gfn2_force_symmetries_and_invariances() -> None:
    calc = Calculator(
        "gfn2-xtb",
        device="cpu",
        energy_tolerance=1.0e-12,
        density_tolerance=1.0e-10,
    )
    cell = _triclinic_h2o_cell()
    base = calc.singlepoint(cell, properties=("energy", "forces"))
    assert base.forces is not None

    # 1. Rigid Cartesian translation invariance.
    res_shift = calc.singlepoint(
        cell.with_positions(cell.positions + np.array([2.71, -3.14, 1.41])),
        properties=("energy", "forces"),
    )
    assert res_shift.forces is not None
    np.testing.assert_allclose(res_shift.forces, base.forces, atol=1.0e-10)

    # 2. Integer lattice-image shift of individual atoms (unwrapped equivalence).
    L = cell.lattice_matrix
    img_pos = cell.positions.copy()
    img_pos[0] = img_pos[0] + 2.0 * L[0] - L[1] + 3.0 * L[2]
    img_pos[2] = img_pos[2] - L[0] + L[2]
    res_img = calc.singlepoint(
        cell.with_positions(img_pos), properties=("energy", "forces")
    )
    assert res_img.forces is not None
    np.testing.assert_allclose(res_img.forces, base.forces, atol=1.0e-10)

    # 3. Atom permutation covariance.
    rev_cell = Cell(atoms=list(reversed(cell.atoms)), lattice=L)
    res_perm = calc.singlepoint(rev_cell, properties=("energy", "forces"))
    assert res_perm.forces is not None
    np.testing.assert_allclose(res_perm.forces, base.forces[::-1], atol=1.0e-10)

    # 4. Unimodular lattice-basis transformation invariance (L' = U @ L, det U = +1).
    U = np.array([[1, 1, 0], [0, 1, 1], [0, 0, 1]], dtype=np.float64)
    res_unimod = calc.singlepoint(
        Cell(atoms=cell.atoms, lattice=U @ L),
        properties=("energy", "forces"),
    )
    assert res_unimod.forces is not None
    np.testing.assert_allclose(res_unimod.forces, base.forces, atol=1.0e-10)


def test_periodic_gfn2_large_supercell_forces_match_molecular_limit() -> None:
    calc = Calculator(
        "gfn2-xtb",
        device="cpu",
        energy_tolerance=1.0e-11,
        density_tolerance=1.0e-10,
    )
    # Nonpolar stretched H2 converges directly without O(1/L^3) tin-foil dipole force.
    h2 = [Atom("H", (0.0, 0.0, 0.0)), Atom("H", (0.0, 0.0, 1.65))]
    h2_mol = calc.singlepoint(h2, properties=("energy", "forces"))
    h2_pbc = calc.singlepoint(
        Cell(atoms=h2, lattice=np.eye(3) * 80.0),
        properties=("energy", "forces"),
    )
    assert h2_mol.forces is not None and h2_pbc.forces is not None
    np.testing.assert_allclose(h2_pbc.forces, h2_mol.forces, atol=1.0e-8)

    # Polar H2O has an O(1/L^3) tin-foil dipole force; Richardson extrapolation recovers
    # the exact molecular GFN2 forces.
    atoms = [
        Atom("O", (0.0, 0.0, 0.0)),
        Atom("H", (0.0, 1.50, 1.15)),
        Atom("H", (0.0, -1.40, 1.08)),
    ]
    mol = calc.singlepoint(atoms, properties=("energy", "forces"))
    pbc_60 = calc.singlepoint(
        Cell(atoms=atoms, lattice=np.eye(3) * 60.0),
        properties=("energy", "forces"),
    )
    pbc_120 = calc.singlepoint(
        Cell(atoms=atoms, lattice=np.eye(3) * 120.0),
        properties=("energy", "forces"),
    )
    assert (
        mol.forces is not None
        and pbc_60.forces is not None
        and pbc_120.forces is not None
    )
    extrap_forces = (8.0 * pbc_120.forces - pbc_60.forces) / 7.0
    np.testing.assert_allclose(extrap_forces, mol.forces, atol=1.0e-7)


def test_periodic_gfn2_prepared_batch_forces_and_warm_parity() -> None:
    calc = Calculator(
        "gfn2-xtb",
        device="cpu",
        energy_tolerance=1.0e-11,
        density_tolerance=1.0e-10,
    )
    lif = _distorted_lif_cell()
    h2o = _triclinic_h2o_cell()
    ref_lif = calc.singlepoint(lif, properties=("energy", "forces"))
    ref_h2o = calc.singlepoint(h2o, properties=("energy", "forces"))
    assert ref_lif.forces is not None and ref_h2o.forces is not None

    with calc.prepare_batch([lif, h2o], warm_start=True) as batch:
        out = batch.execute(properties=("energy", "forces"))
        assert out.items[0].forces is not None and out.items[1].forces is not None
        np.testing.assert_allclose(out.items[0].forces, ref_lif.forces, atol=1.0e-11)
        np.testing.assert_allclose(out.items[1].forces, ref_h2o.forces, atol=1.0e-11)

        # Warm-start displaced geometry parity against fresh singlepoint forces.
        disp_lif = lif.positions.copy()
        disp_lif[1, 0] += 0.03
        ref_disp = calc.singlepoint(
            lif.with_positions(disp_lif), properties=("energy", "forces")
        )
        assert ref_disp.forces is not None
        out_warm = batch.execute(
            coordinates=[disp_lif, None],
            properties=("energy", "forces"),
        )
        assert out_warm.items[0].warm_start_used
        assert out_warm.items[0].forces is not None
        np.testing.assert_allclose(
            out_warm.items[0].forces, ref_disp.forces, atol=1.0e-10
        )
