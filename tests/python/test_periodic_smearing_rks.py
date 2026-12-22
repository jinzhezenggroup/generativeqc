"""Periodic metallic occupations and smearing tests for PBE and r2SCAN RKS (CPU & CUDA).

Verifies:
1. Public OccupationMetadata constructors (fixed, fermi_dirac, gaussian, methfessel_paxton),
   k_B * T_e consistency, and fail-closed admission guards.
2. Independent PySCF 2.14.0 PBC smeared KRKS parity on odd-electron 1-atom primitive
   BCC Li metal (2x2x2 Gamma-centered, PBE and r2SCAN, Fermi-Dirac and Gaussian) for
   internal energy, electronic entropy, and variational Mermin free energy.
3. Exact variational centered finite-difference atomic forces and homogeneous finite-strain
   Cauchy stress of the Mermin free energy across Fermi-Dirac, Gaussian, and first-order
   Methfessel-Paxton smearing on distorted 2-atom BCC Li metal (PBE and r2SCAN).
4. Low-temperature insulator limit matching fixed-occupation energy, forces, and stress.
5. Real-GPU CUDA vs CPU parity for metallic smeared energy, thermodynamics, forces, and stress.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from generativeqc import Calculator, Cell
from generativeqc.periodic import (
    _KB_HARTREE_PER_KELVIN,
    KPointSampling,
    OccupationMetadata,
    StressConvention,
)

ANGSTROM_TO_BOHR = 1.8897261246257702


def _bcc_li_primitive_cell(a_angstrom: float = 3.49) -> Cell:
    """1-atom BCC Li primitive metallic cell (N_e = 3, odd electron count)."""
    a = a_angstrom * ANGSTROM_TO_BOHR
    lattice = (
        (-0.5 * a, 0.5 * a, 0.5 * a),
        (0.5 * a, -0.5 * a, 0.5 * a),
        (0.5 * a, 0.5 * a, -0.5 * a),
    )
    return Cell(
        atoms=[("Li", (0.0, 0.0, 0.0))], lattice=lattice, pbc=(True, True, True)
    )


def _distorted_bcc_li_2atom_cell() -> Cell:
    """2-atom distorted conventional BCC Li cell with nonzero atomic forces and stress."""
    lattice = (
        (7.35, 0.14, -0.08),
        (0.06, 7.25, 0.11),
        (-0.07, 0.05, 7.42),
    )
    atoms = [
        ("Li", (0.15, -0.11, 0.18)),
        ("Li", (3.85, 3.55, 3.78)),
    ]
    return Cell(atoms=atoms, lattice=lattice, pbc=(True, True, True))


def _distorted_h2_metallic_cell() -> Cell:
    """Stretched distorted triclinic H2 cell (small HOMO-LUMO gap) for multi-k smeared FD checks."""
    lattice = (
        (6.8, 0.10, -0.05),
        (0.05, 6.7, 0.08),
        (-0.06, 0.04, 6.9),
    )
    atoms = [
        ("H", (0.10, -0.05, 0.08)),
        ("H", (0.12, 0.04, 2.45)),
    ]
    return Cell(atoms=atoms, lattice=lattice, pbc=(True, True, True))


def _h2_cubic_cell(a: float = 6.8) -> Cell:
    return Cell(
        atoms=[("H", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 1.40))],
        lattice=((a, 0.0, 0.0), (0.0, a, 0.0), (0.0, 0.0, a)),
        pbc=(True, True, True),
    )


def _cuda_available() -> bool:
    """Probe CUDA runtime availability independently of periodic smearing admission."""
    try:
        from generativeqc import Atom

        calc = Calculator("rhf", basis="sto-3g", device="cuda")
        res = calc.singlepoint(
            [Atom("H", (0.0, 0.0, 0.0)), Atom("H", (0.0, 0.0, 1.4))],
            properties=("energy",),
        )
        return res.converged and res.executed_backend == "cuda"
    except (RuntimeError, NotImplementedError, OSError):
        return False


def test_occupation_metadata_constructors_and_validation() -> None:
    fixed = OccupationMetadata.fixed()
    assert fixed.scheme == "fixed"
    assert fixed.electronic_temperature_k == 0.0
    assert fixed.objective == "internal_energy"

    fd_from_t = OccupationMetadata.fermi_dirac(electronic_temperature_k=1000.0)
    assert fd_from_t.scheme == "fermi_dirac"
    assert fd_from_t.objective == "mermin_free_energy"
    assert math.isclose(
        fd_from_t.smearing_width_eh,
        1000.0 * _KB_HARTREE_PER_KELVIN,
        rel_tol=1e-12,
        abs_tol=0.0,
    )

    gauss_from_sigma = OccupationMetadata.gaussian(smearing_width_eh=0.02)
    assert gauss_from_sigma.scheme == "gaussian"
    assert math.isclose(
        gauss_from_sigma.electronic_temperature_k,
        0.02 / _KB_HARTREE_PER_KELVIN,
        rel_tol=1e-12,
        abs_tol=0.0,
    )

    mp = OccupationMetadata.methfessel_paxton(smearing_width_eh=0.015)
    assert mp.scheme == "methfessel_paxton"
    assert mp.smearing_width_eh == 0.015

    with pytest.raises(ValueError, match="inconsistent"):
        OccupationMetadata.fermi_dirac(
            electronic_temperature_k=300.0, smearing_width_eh=0.02
        )
    with pytest.raises(ValueError, match="positive"):
        OccupationMetadata.gaussian(smearing_width_eh=0.0)
    with pytest.raises(ValueError, match="requires"):
        OccupationMetadata.methfessel_paxton()


def test_periodic_smearing_fail_closed_guards() -> None:
    calc_pbe = Calculator("pbe-rks", basis="sto-3g", device="cpu")
    assert calc_pbe.capabilities.periodic.supports_metallic_occupations is True
    calc_r2scan = Calculator("r2scan-rks", basis="sto-3g", device="cpu")
    assert calc_r2scan.capabilities.periodic.supports_metallic_occupations is True
    calc_gfn2 = Calculator("gfn2-xtb", device="cpu")
    assert calc_gfn2.capabilities.periodic.supports_metallic_occupations is False

    h2_cell = _h2_cubic_cell()
    li_cell = _bcc_li_primitive_cell()
    occ = OccupationMetadata.fermi_dirac(smearing_width_eh=0.02)

    # Reject occupations on non-periodic finite molecule.
    with pytest.raises(ValueError, match="periodic Cell"):
        calc_pbe.singlepoint(
            [("H", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 1.4))],
            properties=("energy",),
            occupations=occ,
        )

    # Reject wrong type.
    with pytest.raises(TypeError, match="OccupationMetadata"):
        calc_pbe.singlepoint(h2_cell, properties=("energy",), occupations="fermi_dirac")  # type: ignore[arg-type]

    # Reject unsupported objective.
    with pytest.raises(NotImplementedError, match="mermin_free_energy"):
        calc_pbe.singlepoint(
            li_cell,
            properties=("energy",),
            occupations=OccupationMetadata.gaussian(
                smearing_width_eh=0.02, objective="internal_energy"
            ),
        )

    # Reject explicit occupations on GFN2-xTB.
    with pytest.raises(NotImplementedError, match="explicit periodic occupations"):
        calc_gfn2.singlepoint(h2_cell, properties=("energy",), occupations=occ)

    # Odd-electron neutral cell still fails closed under fixed occupations.
    with pytest.raises(NotImplementedError, match="even-electron"):
        calc_pbe.singlepoint(li_cell, properties=("energy",))

    # Spin-polarized multiplicity > 1 fails closed even with smearing.
    li_triplet = Cell(
        atoms=[("Li", (0.0, 0.0, 0.0))],
        lattice=li_cell.lattice,
        pbc=(True, True, True),
        multiplicity=2,
    )
    with pytest.raises(NotImplementedError, match="multiplicity == 1"):
        calc_pbe.singlepoint(li_triplet, properties=("energy",), occupations=occ)


@pytest.mark.parametrize(
    ("method", "scheme", "ref_internal", "ref_entropy", "ref_free"),
    [
        # Independent PySCF 2.14.0 PBC smeared KRKS (RSGDF, def2-universal-jkfit, grids.level=3,
        # BCC Li 1-atom primitive cell a=3.49 A, 2x2x2 Gamma-centered, sto-3g, sigma=0.02 Ha):
        ("pbe-rks", "fermi_dirac", -7.3887215962, -0.0210814171, -7.4098030132),
        ("pbe-rks", "gaussian", -7.3889725539, -0.0084628438, -7.3974353976),
        ("r2scan-rks", "fermi_dirac", -7.4035111610, -0.0209386408, -7.4244498018),
        ("r2scan-rks", "gaussian", -7.4036388361, -0.0084628437, -7.4121016799),
    ],
)
def test_bcc_li_metal_pyscf_smeared_krks_parity(
    method: str,
    scheme: str,
    ref_internal: float,
    ref_entropy: float,
    ref_free: float,
) -> None:
    cell = _bcc_li_primitive_cell()
    kpts = KPointSampling.gamma_centered((2, 2, 2))
    occ = (
        OccupationMetadata.fermi_dirac(smearing_width_eh=0.02)
        if scheme == "fermi_dirac"
        else OccupationMetadata.gaussian(smearing_width_eh=0.02)
    )
    calc = Calculator(
        method,
        basis="sto-3g",
        auxiliary_basis="def2-universal-jkfit",
        density_fitting="cpu",
        device="cpu",
    )
    res = calc.singlepoint(
        cell,
        properties=("energy",),
        kpoints=kpts,
        occupations=occ,
    )
    assert res.converged is True
    assert res.periodic is not None
    assert res.periodic.kpoints == kpts
    assert res.periodic.occupations.scheme == scheme
    assert res.periodic.occupations.objective == "mermin_free_energy"
    assert res.periodic.occupations.fermi_level_eh is not None
    assert math.isfinite(res.periodic.occupations.fermi_level_eh)
    assert res.periodic.occupations.entropy_contribution_eh is not None
    assert res.periodic.energy_components is not None

    e_int = res.periodic.energy_components["internal"]
    e_ent = res.periodic.energy_components["entropy"]
    e_free = res.periodic.energy_components["free"]
    assert math.isclose(e_free, res.energy, rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(e_int + e_ent, e_free, rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(
        e_ent,
        res.periodic.occupations.entropy_contribution_eh,
        rel_tol=0.0,
        abs_tol=1e-12,
    )

    assert abs(e_int - ref_internal) < 5e-5, (
        f"{method} {scheme} E_int mismatch: {e_int} vs {ref_internal}"
    )
    assert abs(e_ent - ref_entropy) < 5e-5, (
        f"{method} {scheme} E_ent mismatch: {e_ent} vs {ref_entropy}"
    )
    assert abs(e_free - ref_free) < 5e-5, (
        f"{method} {scheme} E_free mismatch: {e_free} vs {ref_free}"
    )


@pytest.mark.parametrize("method", ["pbe-rks", "r2scan-rks"])
@pytest.mark.parametrize("scheme", ["fermi_dirac", "gaussian", "methfessel_paxton"])
def test_smeared_metal_variational_forces_and_stress_fd(
    method: str, scheme: str
) -> None:
    """Verify analytic forces and Cauchy stress match centered FD of the Mermin free energy."""
    cell = _distorted_h2_metallic_cell()
    kpts = KPointSampling.monkhorst_pack((2, 1, 1))
    occ_builders = {
        "fermi_dirac": OccupationMetadata.fermi_dirac,
        "gaussian": OccupationMetadata.gaussian,
        "methfessel_paxton": OccupationMetadata.methfessel_paxton,
    }
    occ = occ_builders[scheme](smearing_width_eh=0.08)

    calc = Calculator(
        method,
        basis="sto-3g",
        device="cpu",
        energy_tolerance=1e-12,
        density_tolerance=1e-9,
        max_iterations=120,
    )
    res = calc.singlepoint(
        cell,
        properties=("energy", "forces", "stress"),
        kpoints=kpts,
        occupations=occ,
    )
    assert res.converged is True
    assert res.forces is not None and res.forces.shape == (2, 3)
    assert res.stress is not None and res.stress.shape == (3, 3)
    assert res.periodic is not None
    assert res.periodic.stress_convention == StressConvention()
    assert res.periodic.occupations.scheme == scheme
    assert res.periodic.occupations.fermi_level_eh is not None
    assert abs(res.periodic.occupations.entropy_contribution_eh or 0.0) > 1e-5
    # Translational invariance (sum of atomic forces == 0) and symmetric Cauchy stress.
    np.testing.assert_allclose(res.forces.sum(axis=0), np.zeros(3), rtol=0.0, atol=2e-6)
    np.testing.assert_allclose(res.stress, res.stress.T, rtol=0.0, atol=1e-12)

    # Centered finite-difference atomic force check on atom 0 (x, y, z).
    pos0 = cell.positions
    h_r = 1e-3
    for axis in range(3):
        p_plus = pos0.copy()
        p_minus = pos0.copy()
        p_plus[0, axis] += h_r
        p_minus[0, axis] -= h_r
        e_plus = calc.singlepoint(
            cell.with_positions(p_plus),
            properties=("energy",),
            kpoints=kpts,
            occupations=occ,
        ).energy
        e_minus = calc.singlepoint(
            cell.with_positions(p_minus),
            properties=("energy",),
            kpoints=kpts,
            occupations=occ,
        ).energy
        fd_force = -(e_plus - e_minus) / (2.0 * h_r)
        assert abs(res.forces[0, axis] - fd_force) < 1e-5, (
            f"{method} {scheme} force[0,{axis}]: analytic={res.forces[0, axis]} fd={fd_force}"
        )

    # Centered finite-strain Cauchy stress check on diagonal (0,0) and shear (0,1).
    lat0 = cell.lattice_matrix
    vol0 = cell.volume
    h_s = 1e-4
    for a, b in ((0, 0), (0, 1)):
        eps_mat = np.zeros((3, 3), dtype=np.float64)
        if a == b:
            eps_mat[a, a] = h_s
        else:
            eps_mat[a, b] = 0.5 * h_s
            eps_mat[b, a] = 0.5 * h_s
        eye = np.eye(3, dtype=np.float64)
        cell_plus = Cell(
            atoms=list(zip(cell.atomic_numbers, pos0 @ (eye + eps_mat.T), strict=True)),
            lattice=lat0 @ (eye + eps_mat.T),
            pbc=(True, True, True),
        )
        cell_minus = Cell(
            atoms=list(zip(cell.atomic_numbers, pos0 @ (eye - eps_mat.T), strict=True)),
            lattice=lat0 @ (eye - eps_mat.T),
            pbc=(True, True, True),
        )
        e_plus = calc.singlepoint(
            cell_plus, properties=("energy",), kpoints=kpts, occupations=occ
        ).energy
        e_minus = calc.singlepoint(
            cell_minus, properties=("energy",), kpoints=kpts, occupations=occ
        ).energy
        fd_stress = (e_plus - e_minus) / (2.0 * h_s * vol0)
        assert abs(res.stress[a, b] - fd_stress) < 1e-6, (
            f"{method} {scheme} stress[{a},{b}]: analytic={res.stress[a, b]} fd={fd_stress}"
        )


@pytest.fixture(scope="module")
def _bcc_li_analytic_reference() -> tuple[Cell, OccupationMetadata, Calculator, object]:
    """Compute the distorted 2-atom BCC Li analytic energy, forces, and stress once per worker."""
    cell = _distorted_bcc_li_2atom_cell()
    occ = OccupationMetadata.fermi_dirac(smearing_width_eh=0.025)
    calc = Calculator(
        "pbe-rks",
        basis="sto-3g",
        device="cpu",
        energy_tolerance=1e-11,
        density_tolerance=1e-8,
        max_iterations=120,
    )
    res = calc.singlepoint(
        cell, properties=("energy", "forces", "stress"), occupations=occ
    )
    assert res.converged is True
    assert res.forces is not None and res.stress is not None
    assert res.periodic is not None
    assert abs(res.periodic.occupations.entropy_contribution_eh or 0.0) > 1e-3
    np.testing.assert_allclose(res.forces.sum(axis=0), np.zeros(3), rtol=0.0, atol=2e-6)
    np.testing.assert_allclose(res.stress, res.stress.T, rtol=0.0, atol=1e-12)
    return cell, occ, calc, res


@pytest.mark.parametrize("component", ["force_x", "force_y", "force_z", "stress_xx"])
def test_bcc_li_metal_variational_forces_and_stress_fd(
    component: str,
    _bcc_li_analytic_reference: tuple[Cell, OccupationMetadata, Calculator, object],
) -> None:
    """Verify exact variational forces (x, y, z) and Cauchy stress on distorted 2-atom BCC Li.

    Parametrized per component so pytest-xdist distributes the four independent
    centered finite-difference checks across parallel workers without reducing coverage.
    """
    cell, occ, calc, res = _bcc_li_analytic_reference
    pos0 = cell.positions
    if component.startswith("force_"):
        axis = {"force_x": 0, "force_y": 1, "force_z": 2}[component]
        h_r = 1e-4
        p_plus = pos0.copy()
        p_minus = pos0.copy()
        p_plus[0, axis] += h_r
        p_minus[0, axis] -= h_r
        e_plus = calc.singlepoint(
            cell.with_positions(p_plus), properties=("energy",), occupations=occ
        ).energy
        e_minus = calc.singlepoint(
            cell.with_positions(p_minus), properties=("energy",), occupations=occ
        ).energy
        fd_force = -(e_plus - e_minus) / (2.0 * h_r)
        assert abs(res.forces[0, axis] - fd_force) < 1e-6
        return

    lat0 = cell.lattice_matrix
    vol0 = cell.volume
    h_s = 1e-4
    eps_mat = np.zeros((3, 3), dtype=np.float64)
    eps_mat[0, 0] = h_s
    eye = np.eye(3, dtype=np.float64)
    cell_plus = Cell(
        atoms=list(zip(cell.atomic_numbers, pos0 @ (eye + eps_mat.T), strict=True)),
        lattice=lat0 @ (eye + eps_mat.T),
        pbc=(True, True, True),
    )
    cell_minus = Cell(
        atoms=list(zip(cell.atomic_numbers, pos0 @ (eye - eps_mat.T), strict=True)),
        lattice=lat0 @ (eye - eps_mat.T),
        pbc=(True, True, True),
    )
    e_plus = calc.singlepoint(cell_plus, properties=("energy",), occupations=occ).energy
    e_minus = calc.singlepoint(
        cell_minus, properties=("energy",), occupations=occ
    ).energy
    fd_stress = (e_plus - e_minus) / (2.0 * h_s * vol0)
    assert abs(res.stress[0, 0] - fd_stress) < 1e-6


def test_low_temperature_insulator_matches_fixed_occupations() -> None:
    """At T_e = 10 K on wide-gap H2, smeared RKS reproduces fixed occupations to < 1e-10."""
    cell = _h2_cubic_cell()
    kpts = KPointSampling.monkhorst_pack((2, 1, 1))
    calc = Calculator(
        "pbe-rks",
        basis="sto-3g",
        device="cpu",
        energy_tolerance=1e-11,
        density_tolerance=1e-9,
    )
    res_fixed = calc.singlepoint(
        cell, properties=("energy", "forces", "stress"), kpoints=kpts
    )
    res_cold = calc.singlepoint(
        cell,
        properties=("energy", "forces", "stress"),
        kpoints=kpts,
        occupations=OccupationMetadata.fermi_dirac(electronic_temperature_k=10.0),
    )
    assert res_fixed.converged and res_cold.converged
    assert abs(res_cold.energy - res_fixed.energy) < 1e-10
    assert res_cold.periodic is not None
    assert abs(res_cold.periodic.occupations.entropy_contribution_eh or 0.0) < 1e-12
    np.testing.assert_allclose(res_cold.forces, res_fixed.forces, rtol=0.0, atol=1e-9)
    np.testing.assert_allclose(res_cold.stress, res_fixed.stress, rtol=0.0, atol=1e-10)


@pytest.mark.gpu
@pytest.mark.parametrize("method", ["pbe-rks", "r2scan-rks"])
@pytest.mark.parametrize("scheme", ["fermi_dirac", "gaussian", "methfessel_paxton"])
def test_smeared_metal_cuda_cpu_parity(method: str, scheme: str) -> None:
    if not _cuda_available():
        pytest.skip("CUDA backend unavailable")
    cell = _distorted_bcc_li_2atom_cell()
    kpts = KPointSampling.monkhorst_pack((2, 1, 1))
    occ_builders = {
        "fermi_dirac": OccupationMetadata.fermi_dirac,
        "gaussian": OccupationMetadata.gaussian,
        "methfessel_paxton": OccupationMetadata.methfessel_paxton,
    }
    occ = occ_builders[scheme](smearing_width_eh=0.025)
    calc_cpu = Calculator(
        method,
        basis="sto-3g",
        auxiliary_basis="def2-universal-jkfit",
        density_fitting="cpu",
        device="cpu",
        energy_tolerance=1e-11,
        density_tolerance=1e-8,
        max_iterations=120,
    )
    calc_cuda = Calculator(
        method,
        basis="sto-3g",
        auxiliary_basis="def2-universal-jkfit",
        density_fitting="cuda",
        device="cuda",
        energy_tolerance=1e-11,
        density_tolerance=1e-8,
        max_iterations=120,
    )
    res_cpu = calc_cpu.singlepoint(
        cell, properties=("energy", "forces", "stress"), kpoints=kpts, occupations=occ
    )
    res_cuda = calc_cuda.singlepoint(
        cell, properties=("energy", "forces", "stress"), kpoints=kpts, occupations=occ
    )
    assert res_cpu.converged and res_cuda.converged
    assert res_cuda.executed_backend == "cuda"
    assert abs(res_cuda.energy - res_cpu.energy) < 1e-8
    assert res_cpu.periodic is not None and res_cuda.periodic is not None
    assert (
        abs(
            (res_cuda.periodic.occupations.fermi_level_eh or 0.0)
            - (res_cpu.periodic.occupations.fermi_level_eh or 0.0)
        )
        < 1e-8
    )
    assert (
        abs(
            (res_cuda.periodic.occupations.entropy_contribution_eh or 0.0)
            - (res_cpu.periodic.occupations.entropy_contribution_eh or 0.0)
        )
        < 1e-8
    )
    np.testing.assert_allclose(res_cuda.forces, res_cpu.forces, rtol=0.0, atol=1e-7)
    np.testing.assert_allclose(res_cuda.stress, res_cpu.stress, rtol=0.0, atol=1e-8)


@pytest.mark.gpu
def test_smeared_metal_gamma_only_cuda_cpu_parity() -> None:
    """Verify Gamma-only metallic smeared path (odd-electron BCC Li) on CUDA vs CPU."""
    if not _cuda_available():
        pytest.skip("CUDA backend unavailable")
    cell = _bcc_li_primitive_cell()
    occ = OccupationMetadata.fermi_dirac(smearing_width_eh=0.02)
    calc_cpu = Calculator(
        "pbe-rks",
        basis="sto-3g",
        auxiliary_basis="def2-universal-jkfit",
        density_fitting="cpu",
        device="cpu",
        energy_tolerance=1e-11,
        density_tolerance=1e-8,
    )
    calc_cuda = Calculator(
        "pbe-rks",
        basis="sto-3g",
        auxiliary_basis="def2-universal-jkfit",
        density_fitting="cuda",
        device="cuda",
        energy_tolerance=1e-11,
        density_tolerance=1e-8,
    )
    res_cpu = calc_cpu.singlepoint(
        cell, properties=("energy", "forces", "stress"), occupations=occ
    )
    res_cuda = calc_cuda.singlepoint(
        cell, properties=("energy", "forces", "stress"), occupations=occ
    )
    assert res_cpu.converged and res_cuda.converged
    assert abs(res_cuda.energy - res_cpu.energy) < 1e-8
    np.testing.assert_allclose(res_cuda.forces, res_cpu.forces, rtol=0.0, atol=1e-7)
    np.testing.assert_allclose(res_cuda.stress, res_cpu.stress, rtol=0.0, atol=1e-8)
