"""Native CPU Gamma-point periodic all-electron RKS PBE energy qualification (Issue #805 P2.1)."""

from __future__ import annotations

import dataclasses
import json
import math
from typing import TYPE_CHECKING

import numpy as np
import pytest
from generativeqc import (
    Atom,
    Calculator,
    Cell,
    PrecisionCalculator,
)
from generativeqc.basis import BasisProvenance, BasisSet, BasisShell, ElementBasis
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


def _lih_cubic_cell(box_bohr: float = 8.0) -> Cell:
    return Cell(
        atoms=[Atom("Li", (0.0, 0.0, 0.0)), Atom("H", (0.0, 0.0, 3.0))],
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


def _pyscf_pbc_pbe_energy(
    cell: Cell, *, basis: str, auxbasis: str, cart: bool
) -> float | None:
    """Compute independent PySCF PBC RS-GDF RKS PBE energy when PySCF is installed."""
    try:
        from pyscf.pbc import dft as pbc_dft
        from pyscf.pbc import gto as pbc_gto
    except ImportError:
        return None
    py_cell = pbc_gto.Cell()
    py_cell.atom = [(a.atomic_number, tuple(a.position)) for a in cell.atoms]
    py_cell.a = np.asarray(cell.lattice, dtype=np.float64)
    py_cell.unit = "Bohr"
    py_cell.basis = basis
    py_cell.cart = cart
    py_cell.verbose = 0
    py_cell.build()
    mf = pbc_dft.RKS(py_cell).rs_density_fit(auxbasis=auxbasis)
    mf.xc = "pbe"
    mf.grids.level = 3
    energy = float(mf.kernel())
    assert mf.converged
    return energy


def test_periodic_pbe_capabilities_and_metadata_contract() -> None:
    calc = Calculator("pbe-rks", basis="sto-3g", device="cpu")
    pcaps = calc.capabilities.periodic
    assert pcaps.supported is True
    assert pcaps.supported_dimensionalities == frozenset({3})
    assert pcaps.supported_properties == frozenset({"energy"})
    assert pcaps.supported_backends == frozenset({"cpu"})
    assert pcaps.supports_gamma_only is True
    assert pcaps.supports_kpoints is False
    assert pcaps.supports_metallic_occupations is False
    assert pcaps.supports_exact_exchange is False

    cell = _h2_cubic_cell()
    res = calc.singlepoint(cell, properties=("energy",))
    assert res.converged is True
    assert res.forces is None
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
    assert math.isclose(
        res.periodic.volume_bohr3, cell.volume, rel_tol=0.0, abs_tol=1e-12
    )


@pytest.mark.parametrize(
    ("name", "cell_fn", "basis", "pinned_ref", "tol"),
    [
        ("h2_sto3g", _h2_cubic_cell, "sto-3g", -1.1606839734, 5.0e-6),
        ("h2_def2_svp", _h2_cubic_cell, "def2-svp", -1.1707825445, 3.0e-5),
        ("triclinic_h2o_sto3g", _triclinic_h2o_cell, "sto-3g", -75.2247242590, 5.0e-6),
        ("lih_sto3g", _lih_cubic_cell, "sto-3g", -7.9907708143, 8.0e-5),
        ("diamond_c_sto3g", _diamond_primitive_cell, "sto-3g", -74.0870710866, 5.0e-5),
    ],
)
def test_periodic_pbe_rks_parity_vs_pyscf_rsgdf(
    name: str,
    cell_fn: Callable[[], Cell],
    basis: str,
    pinned_ref: float,
    tol: float,
) -> None:
    cell = cell_fn()
    calc = Calculator(
        "pbe-rks",
        basis=basis,
        device="cpu",
        density_fitting=True,
        auxiliary_basis="def2-universal-jkfit",
    )
    res = calc.singlepoint(cell, properties=("energy",))
    assert res.converged is True
    assert abs(res.energy - pinned_ref) < tol, (
        f"{name}: GQC={res.energy:.10f} vs pinned PySCF={pinned_ref:.10f} "
        f"(diff={res.energy - pinned_ref:+.2e}, tol={tol:.1e})"
    )

    pyscf_cart = basis == "sto-3g"
    live_ref = _pyscf_pbc_pbe_energy(
        cell, basis=basis, auxbasis="def2-universal-jkfit", cart=pyscf_cart
    )
    if live_ref is not None:
        assert abs(res.energy - live_ref) < tol, (
            f"{name}: GQC={res.energy:.10f} vs live PySCF={live_ref:.10f}"
        )


def test_periodic_pbe_rks_spherical_aux_and_automatic_etb_parity() -> None:
    h2o = _triclinic_h2o_cell()

    # Automatic zero-config ETB auxiliary basis.
    calc_etb = Calculator("pbe-rks", basis="sto-3g", device="cpu")
    res_etb = calc_etb.singlepoint(h2o, properties=("energy",))
    assert res_etb.converged is True
    assert abs(res_etb.energy - (-75.2247977146)) < 5.0e-4

    # Explicit spherical def2-universal-jkfit matches PySCF spherical RSGDF to < 5e-6 Ha.
    base = Calculator(
        "pbe-rks",
        basis="sto-3g",
        device="cpu",
        density_fitting=True,
        auxiliary_basis="def2-universal-jkfit",
    )
    sph_aux = dataclasses.replace(base._auxiliary_basis, representation="spherical")
    calc_sph = Calculator(
        "pbe-rks",
        basis="sto-3g",
        device="cpu",
        density_fitting=True,
        auxiliary_basis=sph_aux,
    )
    res_sph = calc_sph.singlepoint(h2o, properties=("energy",))
    assert res_sph.converged is True
    assert abs(res_sph.energy - (-75.2247977146)) < 5.0e-6

    live_sph = _pyscf_pbc_pbe_energy(
        h2o, basis="sto-3g", auxbasis="def2-universal-jkfit", cart=False
    )
    if live_sph is not None:
        assert abs(res_sph.energy - live_sph) < 5.0e-6


def test_periodic_pbe_rks_physical_symmetries() -> None:
    """Verify rigid translation, wrapping, unimodular lattice transform, and 3-D rotation."""
    base_cell = _triclinic_h2o_cell()
    calc = Calculator("pbe-rks", basis="sto-3g", device="cpu")
    e_ref = calc.singlepoint(base_cell, properties=("energy",)).energy

    # 1. Rigid translation.
    shift = np.array([1.7, -2.3, 0.9])
    translated = base_cell.with_positions(base_cell.positions + shift)
    e_trans = calc.singlepoint(translated, properties=("energy",)).energy
    assert abs(e_trans - e_ref) < 1.0e-7

    # 2. Integer lattice wrapping of individual atoms.
    lat = base_cell.lattice_matrix
    wrapped_pos = base_cell.positions.copy()
    wrapped_pos[0] += lat[0] - 2.0 * lat[1]
    wrapped_pos[2] += -lat[2] + lat[0]
    wrapped = base_cell.with_positions(wrapped_pos)
    e_wrap = calc.singlepoint(wrapped, properties=("energy",)).energy
    assert abs(e_wrap - e_ref) < 1.0e-7

    # 3. Unimodular lattice-basis transform U with det(U) = +1.
    u = np.array([[1, 1, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float64)
    unimodular = base_cell.with_lattice(u @ lat)
    e_uni = calc.singlepoint(unimodular, properties=("energy",)).energy
    assert abs(e_uni - e_ref) < 1.0e-7

    # 4. Proper 3-D rotation R in SO(3).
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
    e_rot = calc.singlepoint(rotated, properties=("energy",)).energy
    assert abs(e_rot - e_ref) < 1.0e-6


def test_periodic_pbe_rks_converges_to_molecular_pbe_in_large_supercell() -> None:
    atoms = [Atom("H", (0.0, 0.0, 0.0)), Atom("H", (0.0, 0.0, 1.4))]
    mol_calc = Calculator("pbe-rks", basis="sto-3g", device="cpu")
    e_mol = mol_calc.singlepoint(atoms, properties=("energy",)).energy

    e_small = mol_calc.singlepoint(_h2_cubic_cell(8.0), properties=("energy",)).energy
    e_large = mol_calc.singlepoint(_h2_cubic_cell(14.0), properties=("energy",)).energy
    assert abs(e_large - e_mol) < abs(e_small - e_mol)
    assert abs(e_large - e_mol) < 2.0e-4


def test_periodic_pbe_rks_fail_closed_guards() -> None:
    cell = _h2_cubic_cell()
    calc = Calculator("pbe-rks", basis="sto-3g", device="cpu")

    # Non-admitted properties and endpoints.
    with pytest.raises(NotImplementedError):
        calc.singlepoint(cell, properties=("energy", "forces"))
    with pytest.raises(NotImplementedError):
        calc.singlepoint(cell, properties=("energy", "stress"))
    with pytest.raises(NotImplementedError):
        calc.prepare_batch([cell])
    with pytest.raises(NotImplementedError):
        calc.singlepoint_components(cell)
    with pytest.raises(NotImplementedError):
        calc.check_stability(cell)
    with pytest.raises(NotImplementedError):
        calc.hessian(cell)  # type: ignore[arg-type]

    # Charged, open-shell, and odd-electron cells fail closed before native SCF.
    charged_cell = Cell(
        atoms=[Atom("H", (0.0, 0.0, 0.0)), Atom("H", (0.0, 0.0, 1.4))],
        lattice=np.eye(3) * 8.0,
        charge=1,
        multiplicity=2,
    )
    with pytest.raises(NotImplementedError, match="neutral"):
        calc.singlepoint(charged_cell, properties=("energy",))

    triplet_cell = Cell(
        atoms=[Atom("H", (0.0, 0.0, 0.0)), Atom("H", (0.0, 0.0, 1.4))],
        lattice=np.eye(3) * 8.0,
        charge=0,
        multiplicity=3,
    )
    with pytest.raises(NotImplementedError, match="singlet"):
        calc.singlepoint(triplet_cell, properties=("energy",))

    odd_cell = Cell(
        atoms=[Atom("H", (0.0, 0.0, 0.0))],
        lattice=np.eye(3) * 8.0,
        charge=0,
        multiplicity=1,
    )
    with pytest.raises(NotImplementedError, match="even-electron"):
        calc.singlepoint(odd_cell, properties=("energy",))

    # Non-admitted DFT variants must NOT inherit periodic PBE admission.
    for method in ("b3lyp-rks", "pbe0-rks", "r2scan-rks", "pbe-d4-rks"):
        other = Calculator(method, basis="sto-3g", device="cpu")
        assert other.capabilities.periodic.supported is False
        with pytest.raises(NotImplementedError):
            other.singlepoint(cell, properties=("energy",))

    # PrecisionCalculator fails closed.
    prec = PrecisionCalculator(method="pbe-rks", basis="sto-3g", device="cpu")
    assert prec.capabilities.periodic.supported is False
    with pytest.raises(NotImplementedError):
        prec.singlepoint(cell)  # type: ignore[arg-type]

    # Explicit ResourceBudget fails closed on periodic inputs until periodic admission exists.
    from generativeqc import ResourceBudget

    budgeted = Calculator(
        "pbe-rks",
        basis="sto-3g",
        device="cpu",
        resource_budget=ResourceBudget(host_bytes=0),
    )
    with pytest.raises(NotImplementedError, match="ResourceBudget"):
        budgeted.singlepoint(cell, properties=("energy",))

    # ECP basis fails closed cleanly before periodic SCF.
    ecp_basis = BasisSet(
        "synthetic-periodic-ecp",
        (
            ElementBasis(
                4,
                (BasisShell(0, ("0.7",), (("1.0",),)),),
                ecp_core_electrons=2,
                ecp_data=json.dumps(
                    [
                        {
                            "ecp_type": "scalar_ecp",
                            "angular_momentum": [0],
                            "r_exponents": [2],
                            "gaussian_exponents": ["0.8"],
                            "coefficients": [["-2.0"]],
                        }
                    ]
                ),
            ),
        ),
        BasisProvenance("synthetic test", "1", "CC0", "0" * 64),
    )
    ecp_cell = Cell(
        atoms=[Atom("Be", (0.0, 0.0, 0.0))],
        lattice=np.eye(3) * 10.0,
    )
    ecp_calc = Calculator("pbe-rks", basis=ecp_basis, device="cpu")
    with pytest.raises(NotImplementedError, match="effective core potentials"):
        ecp_calc.singlepoint(ecp_cell, properties=("energy",))
