"""Scientific and contract qualification for native periodic CPU GFN2-xTB energy (P1.1)."""

from __future__ import annotations

import numpy as np
import pytest
from generativeqc import Atom, Calculator, Cell
from generativeqc.periodic import (
    KPointSampling,
    PeriodicCapabilities,
    PeriodicMetadata,
)


def _lif_rocksalt_cell() -> Cell:
    a = 7.60  # Bohr (~4.02 Angstrom)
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
            Atom("Li", (0.0, 0.0, 0.0)),
            Atom("F", (0.5 * a, 0.5 * a, 0.5 * a)),
        ],
        lattice=lattice,
    )


def _diamond_c_cell() -> Cell:
    a = 6.74  # Bohr (~3.57 Angstrom)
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
            Atom("C", (0.0, 0.0, 0.0)),
            Atom("C", (0.25 * a, 0.25 * a, 0.25 * a)),
        ],
        lattice=lattice,
    )


def _molecular_h2o_crystal_cell() -> Cell:
    lattice = np.diag([9.5, 9.2, 9.8]).astype(np.float64)
    return Cell(
        atoms=[
            Atom("O", (1.2, 1.1, 1.3)),
            Atom("H", (1.2, 2.53, 2.407)),
            Atom("H", (1.2, -0.23, 2.407)),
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
            Atom("H", (1.10, 2.28, 2.01)),
            Atom("H", (1.10, -0.58, 2.01)),
        ],
        lattice=lattice,
    )


def test_periodic_gfn2_cpu_capabilities_and_fail_closed_boundaries() -> None:
    calc = Calculator("gfn2-xtb", device="cpu")
    pcaps = calc.capabilities.periodic
    assert pcaps == PeriodicCapabilities(
        supported=True,
        supported_dimensionalities=frozenset({3}),
        supported_properties=frozenset({"energy", "forces"}),
        supported_backends=frozenset({"cpu"}),
        supports_gamma_only=True,
        supports_kpoints=False,
        supports_metallic_occupations=False,
        supports_exact_exchange=False,
    )

    cell = _lif_rocksalt_cell()

    # Stress and molecular electronic properties remain fail-closed.
    with pytest.raises(NotImplementedError):
        calc.singlepoint(cell, properties=("energy", "stress"))
    with pytest.raises(NotImplementedError):
        calc.singlepoint(cell, properties=("energy", "dipole"))

    # Charged periodic cells fail closed in P1.1.
    charged_cell = Cell(
        atoms=[Atom("H", (0.0, 0.0, 0.0)), Atom("H", (0.0, 0.0, 1.4))],
        lattice=np.eye(3) * 14.0,
        charge=1,
        multiplicity=2,
    )
    with pytest.raises(NotImplementedError):
        calc.singlepoint(charged_cell)

    # Conflicting charge/multiplicity kwargs raise ValueError.
    with pytest.raises(ValueError, match="charge"):
        calc.singlepoint(cell, charge=1)
    with pytest.raises(ValueError, match="multiplicity"):
        calc.singlepoint(cell, multiplicity=3)

    # Non-admitted endpoints fail closed even for CPU gfn2-xtb.
    with pytest.raises(NotImplementedError):
        calc.singlepoint_components(cell)  # type: ignore[arg-type]
    with pytest.raises(NotImplementedError):
        calc.estimate_resources(cell)  # type: ignore[arg-type]
    with pytest.raises(NotImplementedError):
        calc.estimate_resources([cell])  # type: ignore[list-item]
    with pytest.raises(NotImplementedError):
        calc.check_stability(cell)  # type: ignore[arg-type]
    with pytest.raises(NotImplementedError):
        calc.stable_singlepoint(cell)  # type: ignore[arg-type]

    # Mixed periodic + finite batches fail closed.
    finite_h2 = [Atom("H", (0.0, 0.0, 0.0)), Atom("H", (0.0, 0.0, 1.4))]
    with pytest.raises(NotImplementedError):
        calc.prepare_batch([cell, finite_h2])  # type: ignore[list-item]

    # Other methods remain fail-closed.
    for method, kwargs in (
        ("gfn1-xtb", {}),
        ("rhf", {"basis": "sto-3g"}),
        ("pbe-rks", {"basis": "sto-3g"}),
    ):
        other = Calculator(method, device="cpu", **kwargs)
        assert not other.capabilities.periodic.supported
        with pytest.raises(NotImplementedError):
            other.singlepoint(cell)
        with pytest.raises(NotImplementedError):
            other.prepare_batch([cell])


@pytest.mark.parametrize(
    ("name", "atoms", "is_polar"),
    [
        ("H2", [Atom("H", (0.0, 0.0, 0.0)), Atom("H", (0.0, 0.0, 1.40))], False),
        (
            "antiparallel_2H2O",
            [
                Atom("O", (0.0, 0.0, -3.0)),
                Atom("H", (0.0, 1.430, -1.893)),
                Atom("H", (0.0, -1.430, -1.893)),
                Atom("O", (0.0, 0.0, 3.0)),
                Atom("H", (0.0, 1.430, 1.893)),
                Atom("H", (0.0, -1.430, 1.893)),
            ],
            False,
        ),
        (
            "H2O",
            [
                Atom("O", (0.0, 0.0, 0.0)),
                Atom("H", (0.0, 1.430, 1.107)),
                Atom("H", (0.0, -1.430, 1.107)),
            ],
            True,
        ),
        ("HF", [Atom("H", (0.0, 0.0, 0.0)), Atom("F", (0.0, 0.0, 1.733))], True),
    ],
)
def test_periodic_gfn2_large_supercell_converges_to_molecular_limit(
    name: str, atoms: list[Atom], is_polar: bool
) -> None:
    calc = Calculator(
        "gfn2-xtb",
        device="cpu",
        energy_tolerance=1.0e-11,
        density_tolerance=1.0e-10,
    )
    mol_res = calc.singlepoint(atoms, properties=("energy",))
    assert mol_res.converged
    assert mol_res.periodic is None
    assert mol_res.stress is None

    res_60 = calc.singlepoint(
        Cell(atoms=atoms, lattice=np.eye(3) * 60.0),
        properties=("energy",),
    )
    pbc_res = calc.singlepoint(
        Cell(atoms=atoms, lattice=np.eye(3) * 120.0),
        properties=("energy",),
    )
    assert pbc_res.converged
    assert pbc_res.forces is None
    assert pbc_res.stress is None
    assert isinstance(pbc_res.periodic, PeriodicMetadata)
    assert pbc_res.periodic.kpoints == KPointSampling.gamma()
    assert pbc_res.periodic.periodic_backend == "cpu"
    assert pbc_res.periodic.stress_convention is None
    assert pbc_res.periodic.occupations.scheme == "fermi_dirac"
    assert pbc_res.periodic.occupations.objective == "mermin_free_energy"

    diff_60 = res_60.energy - mol_res.energy
    diff_120 = pbc_res.energy - mol_res.energy
    if is_polar:
        # Tin-foil 3-D Ewald image interaction for a polar molecule scales as -2*pi/(3*L^3)*mu^2.
        assert diff_60 < 0.0 and diff_120 < 0.0, (
            f"{name}: expected negative tin-foil shift"
        )
        c60 = diff_60 * (60.0**3)
        c120 = diff_120 * (120.0**3)
        assert abs(c120 - c60) / abs(c120) < 0.02, (
            f"{name}: expected 1/L^3 tin-foil dipole scaling (c60={c60:.6f}, c120={c120:.6f})"
        )
        # Eliminating the leading O(1/L^3) tin-foil term recovers molecular GFN2 to < 5e-8 Eh.
        extrap_err = abs((8.0 * pbc_res.energy - res_60.energy) / 7.0 - mol_res.energy)
        assert extrap_err < 5.0e-8, (
            f"{name}: L->inf extrapolated error {extrap_err:.3e} Eh"
        )
    else:
        # Zero-dipole systems decay as O(1/L^5) (quadrupole-quadrupole) with no 1/L^3 artifact.
        assert abs(diff_120) < 1.0e-7, (
            f"{name}: nonpolar large-cell diff {diff_120:.3e} Eh"
        )
        assert abs(diff_120) < abs(diff_60) / 20.0, (
            f"{name}: expected faster-than-1/L^3 decay "
            f"(L=60: {diff_60:.3e}, L=120: {diff_120:.3e})"
        )


@pytest.mark.parametrize(
    ("fixture_name", "cell"),
    [
        ("ionic_LiF", _lif_rocksalt_cell()),
        ("covalent_diamond_C", _diamond_c_cell()),
        ("molecular_H2O_crystal", _molecular_h2o_crystal_cell()),
        ("triclinic_H2O", _triclinic_h2o_cell()),
    ],
)
def test_periodic_gfn2_symmetry_invariances_and_energy_conservation(
    fixture_name: str, cell: Cell
) -> None:
    calc = Calculator(
        "gfn2-xtb",
        device="cpu",
        energy_tolerance=1.0e-11,
        density_tolerance=1.0e-9,
    )
    base = calc.singlepoint(cell, properties=("energy",))
    assert base.converged
    assert base.forces is None
    assert base.stress is None
    assert base.periodic is not None
    assert base.periodic.cell_identity == cell.cell_identity
    np.testing.assert_allclose(
        base.periodic.lattice_bohr, cell.lattice_matrix, atol=1.0e-14
    )
    assert base.periodic.energy_components is not None

    # Exact energy decomposition conservation.
    comp = base.periodic.energy_components
    internal_sum = (
        comp["core"]
        + comp["es2"]
        + comp["es3"]
        + comp["aes2"]
        + comp["spin"]
        + comp["d4_two_body"]
        + comp["d4_atm"]
        + comp["repulsion"]
    )
    assert abs(internal_sum - comp["internal"]) < 1.0e-12, fixture_name
    assert abs(comp["internal"] + comp["entropy"] - comp["total"]) < 1.0e-12, (
        fixture_name
    )
    assert abs(comp["total"] - base.energy) < 1.0e-12, fixture_name
    assert base.periodic.occupations.entropy_contribution_eh == pytest.approx(
        comp["entropy"], abs=1.0e-12
    )

    # 1. Rigid Cartesian translation invariance.
    shifted_pos = cell.positions + np.array([3.14, -2.71, 1.61])
    res_shift = calc.singlepoint(
        cell.with_positions(shifted_pos), properties=("energy",)
    )
    assert res_shift.energy == pytest.approx(base.energy, abs=1.0e-10)

    # 2. Integer lattice-image translation of individual atoms (unwrapped equivalence).
    L = cell.lattice_matrix
    img_pos = cell.positions.copy()
    img_pos[0] = img_pos[0] + 2.0 * L[0] - L[1] + 3.0 * L[2]
    img_pos[-1] = img_pos[-1] - L[0] + 2.0 * L[2]
    res_img = calc.singlepoint(cell.with_positions(img_pos), properties=("energy",))
    assert res_img.energy == pytest.approx(base.energy, abs=1.0e-10)

    # 3. Atom permutation invariance.
    rev_atoms = list(reversed(cell.atoms))
    res_perm = calc.singlepoint(
        Cell(atoms=rev_atoms, lattice=L), properties=("energy",)
    )
    assert res_perm.energy == pytest.approx(base.energy, abs=1.0e-10)

    # 4. Unimodular lattice-basis transformation invariance (L' = U @ L, det(U) = +1).
    U = np.array([[1, 1, 0], [0, 1, 1], [0, 0, 1]], dtype=np.float64)
    res_unimod = calc.singlepoint(
        Cell(atoms=cell.atoms, lattice=U @ L), properties=("energy",)
    )
    assert res_unimod.energy == pytest.approx(base.energy, abs=1.0e-10)


def test_periodic_prepared_batch_execution_and_warm_lattice_invalidation() -> None:
    calc = Calculator(
        "gfn2-xtb",
        device="cpu",
        energy_tolerance=1.0e-10,
        density_tolerance=1.0e-9,
    )
    lif = _lif_rocksalt_cell()
    diamond = _diamond_c_cell()
    triclinic = _triclinic_h2o_cell()

    ref_lif = calc.singlepoint(lif)
    ref_diamond = calc.singlepoint(diamond)
    ref_triclinic = calc.singlepoint(triclinic)

    with calc.prepare_batch(
        [lif, diamond, triclinic],
        warm_start=True,
    ) as batch:
        out = batch.execute(properties=("energy",))
        assert len(out.items) == 3
        for item, ref, cell in zip(
            out.items,
            (ref_lif, ref_diamond, ref_triclinic),
            (lif, diamond, triclinic),
            strict=True,
        ):
            assert item.converged
            assert item.forces is None
            assert item.stress is None
            assert item.energy == pytest.approx(ref.energy, abs=1.0e-12)
            assert item.periodic is not None
            assert item.periodic.cell_identity == cell.cell_identity
            assert item.periodic.energy_components is not None
            assert item.periodic.energy_components["total"] == pytest.approx(
                item.energy, abs=1.0e-12
            )

        # Update geometry at fixed lattice -> warm-start reused.
        disp_pos = lif.positions.copy()
        disp_pos[1, 0] += 0.04
        lif_disp = lif.with_positions(disp_pos)
        out_warm = batch.execute(
            coordinates=[disp_pos, None, None],
            properties=("energy",),
        )
        assert out_warm.items[0].converged
        assert out_warm.items[0].warm_start_used
        assert out_warm.items[0].periodic is not None
        assert out_warm.items[0].periodic.cell_identity == lif_disp.cell_identity
        ref_disp = calc.singlepoint(lif_disp)
        assert out_warm.items[0].energy == pytest.approx(ref_disp.energy, abs=1.0e-11)

        # Updating the lattice creates a distinct cell_identity and prepared_identity.
        lif_strained = lif_disp.with_lattice(lif_disp.lattice_matrix * 1.03)
        assert lif_strained.cell_identity != lif_disp.cell_identity
        assert lif_strained.prepared_identity != lif_disp.prepared_identity

    # PreparedBatch on the strained cell runs cleanly from fresh state and matches singlepoint.
    with calc.prepare_batch([lif_strained], warm_start=True) as batch_strained:
        out_strained = batch_strained.execute(properties=("energy",))
        assert out_strained.items[0].converged
        assert not out_strained.items[0].warm_start_used
        assert out_strained.items[0].periodic is not None
        assert (
            out_strained.items[0].periodic.cell_identity == lif_strained.cell_identity
        )
        ref_strained = calc.singlepoint(lif_strained)
        assert out_strained.items[0].energy == pytest.approx(
            ref_strained.energy, abs=1.0e-11
        )

    # Per-system nonconvergence in a batch reports clean failure status without crashing.
    tight_calc = Calculator(
        "gfn2-xtb",
        device="cpu",
        max_iterations=1,
        energy_tolerance=1.0e-12,
        density_tolerance=1.0e-12,
    )
    with tight_calc.prepare_batch([lif, triclinic]) as batch:
        out_nc = batch.execute(strict=False, properties=("energy",))
        assert len(out_nc.items) == 2
        assert any(not item.converged for item in out_nc.items)
        assert all(not item.succeeded for item in out_nc.items if not item.converged)


def test_periodic_gfn2_explicit_default_charge_multiplicity_conflict() -> None:
    """Explicit charge=0 or multiplicity=1 must conflict with non-default Cell values."""
    calc = Calculator("gfn2-xtb", device="cpu")
    charged = Cell(
        atoms=[("Li", (0.0, 0.0, 0.0)), ("F", (3.8, 3.8, 3.8))],
        lattice=np.diag([7.6, 7.6, 7.6]),
        charge=1,
    )
    triplet = Cell(
        atoms=[("Li", (0.0, 0.0, 0.0)), ("F", (3.8, 3.8, 3.8))],
        lattice=np.diag([7.6, 7.6, 7.6]),
        multiplicity=3,
    )
    with pytest.raises(ValueError, match="conflicts with Cell.charge"):
        calc.singlepoint(charged, charge=0)
    with pytest.raises(ValueError, match="conflicts with Cell.multiplicity"):
        calc.singlepoint(triplet, multiplicity=1)
    with pytest.raises(NotImplementedError, match="electrically neutral"):
        calc.singlepoint(charged)
    with pytest.raises(NotImplementedError, match="electrically neutral"):
        calc.prepare_batch([charged])
