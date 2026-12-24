"""Spin-polarized periodic UKS (PBE, r2SCAN, PBE0) CPU & CUDA qualification tests."""

from __future__ import annotations

import numpy as np
import pytest
from generativeqc import Atom, Calculator, Cell
from generativeqc.periodic import KPointSampling, OccupationMetadata


def _h2_cell(*, multiplicity: int = 3, bond: float = 1.6, a: float = 6.0) -> Cell:
    return Cell(
        atoms=[
            Atom(1, (0.0, 0.0, 0.0)),
            Atom(1, (0.0, 0.0, bond)),
        ],
        lattice=np.eye(3) * a,
        charge=0,
        multiplicity=multiplicity,
    )


def _distorted_h2_cell(*, multiplicity: int = 3) -> Cell:
    lattice = np.array(
        [
            [6.2, 0.15, 0.0],
            [0.0, 6.0, 0.1],
            [0.0, 0.0, 6.4],
        ],
        dtype=np.float64,
    )
    return Cell(
        atoms=[
            Atom(1, (0.12, -0.08, 0.05)),
            Atom(1, (0.28, 0.11, 1.72)),
        ],
        lattice=lattice,
        charge=0,
        multiplicity=multiplicity,
    )


def _heh_doublet_cell(*, sep: float = 2.0, a: float = 6.0) -> Cell:
    return Cell(
        atoms=[
            Atom(2, (0.0, 0.0, 0.0)),
            Atom(1, (0.0, 0.0, sep)),
        ],
        lattice=np.eye(3) * a,
        charge=0,
        multiplicity=2,
    )


def _bcc_li_cell(*, a: float = 6.5, multiplicity: int = 2) -> Cell:
    lattice = (0.5 * a) * np.array(
        [
            [-1.0, 1.0, 1.0],
            [1.0, -1.0, 1.0],
            [1.0, 1.0, -1.0],
        ],
        dtype=np.float64,
    )
    return Cell(
        atoms=[Atom(3, (0.0, 0.0, 0.0))],
        lattice=lattice,
        charge=0,
        multiplicity=multiplicity,
    )


def _strain_cell(cell: Cell, eps: np.ndarray) -> Cell:
    deform = np.eye(3) + eps
    new_lattice = cell.lattice_matrix @ deform.T
    new_positions = cell.positions @ deform.T
    atoms = [
        Atom(
            atom.atomic_number,
            (float(pos[0]), float(pos[1]), float(pos[2])),
        )
        for atom, pos in zip(cell.atoms, new_positions, strict=True)
    ]
    return Cell(
        atoms=atoms,
        lattice=new_lattice,
        charge=cell.charge,
        multiplicity=cell.multiplicity,
    )


def _has_cuda_periodic_uks() -> bool:
    try:
        calc = Calculator("pbe-uks", basis="sto-3g", device="cuda")
    except (RuntimeError, OSError, NotImplementedError):
        return False
    return bool(calc.capabilities.periodic.supported)


def test_periodic_uks_capabilities_and_validation() -> None:
    """Periodic UKS methods advertise periodic capabilities and reject invalid spin/charge."""
    for method, has_exx in (
        ("pbe-uks", False),
        ("r2scan-uks", False),
        ("pbe0-uks", True),
    ):
        calc = Calculator(method, basis="sto-3g", device="cpu")
        pcaps = calc.capabilities.periodic
        assert pcaps.supported is True
        assert pcaps.supports_kpoints is True
        assert pcaps.supports_metallic_occupations is True
        assert pcaps.supports_exact_exchange is has_exx

    # Non-admitted UKS variants do not inherit periodic admission.
    for method in ("cam-b3lyp-uks", "wb97m-v-uks"):
        other = Calculator(method, basis="sto-3g", device="cpu")
        assert other.capabilities.periodic.supported is False
        with pytest.raises(NotImplementedError):
            other.singlepoint(_h2_cell(multiplicity=3), properties=("energy",))

    # Incompatible spin parity raises ValueError; charged cell raises NotImplementedError.
    pbe_uks = Calculator("pbe-uks", basis="sto-3g", device="cpu")
    with pytest.raises(ValueError, match="multiplicity"):
        pbe_uks.singlepoint(_h2_cell(multiplicity=2), properties=("energy",))
    charged = Cell(
        atoms=[Atom(1, (0.0, 0.0, 0.0)), Atom(1, (0.0, 0.0, 1.6))],
        lattice=np.eye(3) * 6.0,
        charge=1,
        multiplicity=2,
    )
    with pytest.raises(NotImplementedError, match="neutral"):
        pbe_uks.singlepoint(charged, properties=("energy",))


@pytest.mark.parametrize(
    ("rks_method", "uks_method"),
    [
        ("pbe-rks", "pbe-uks"),
        ("r2scan-rks", "r2scan-uks"),
        ("pbe0-rks", "pbe0-uks"),
    ],
)
def test_periodic_uks_matches_rks_for_spin_paired_singlet(
    rks_method: str, uks_method: str
) -> None:
    """Spin-paired singlet periodic UKS reproduces RKS energy, forces, and stress."""
    cell = _distorted_h2_cell(multiplicity=1)
    kpts = KPointSampling.monkhorst_pack((2, 1, 1))
    rks = Calculator(rks_method, basis="sto-3g", device="cpu", energy_tolerance=1e-11)
    uks = Calculator(uks_method, basis="sto-3g", device="cpu", energy_tolerance=1e-11)

    res_r = rks.singlepoint(
        cell, properties=("energy", "forces", "stress"), kpoints=kpts
    )
    res_u = uks.singlepoint(
        cell, properties=("energy", "forces", "stress"), kpoints=kpts
    )
    assert res_r.converged and res_u.converged
    assert res_r.forces is not None and res_u.forces is not None
    assert res_r.stress is not None and res_u.stress is not None
    assert abs(res_u.energy - res_r.energy) < 1e-10
    assert np.max(np.abs(res_u.forces - res_r.forces)) < 1e-8
    assert np.max(np.abs(res_u.stress - res_r.stress)) < 1e-8


@pytest.mark.parametrize(
    ("method", "pyscf_ref_eh"),
    [
        # Independent PySCF 2.14.0 KUKS + RSGDF + BeckeGrids(level=5, prec=1e-12)
        # references (a=6.0 Bohr, H2 d=1.6 Bohr, 2x1x1 Gamma-centered mesh,
        # supercell spin=4, sto-3g):
        ("pbe-uks", -0.5937971133),
        ("r2scan-uks", -0.5942955633),
        ("pbe0-uks", -0.5995808585),
    ],
)
def test_periodic_uks_open_shell_energy_vs_pyscf(
    method: str, pyscf_ref_eh: float
) -> None:
    """Open-shell triplet H2 periodic UKS matches independent PySCF 2.14.0 KUKS energies."""
    cell = _h2_cell(multiplicity=3, bond=1.6, a=6.0)
    kpts = KPointSampling.gamma_centered((2, 1, 1))
    calc = Calculator(
        method,
        basis="sto-3g",
        device="cpu",
        energy_tolerance=1e-10,
        density_tolerance=1e-8,
    )
    res = calc.singlepoint(cell, properties=("energy",), kpoints=kpts)
    assert res.converged
    assert abs(res.energy - pyscf_ref_eh) < 1e-3


@pytest.mark.parametrize("method", ["pbe-uks", "r2scan-uks", "pbe0-uks"])
def test_periodic_uks_forces_and_stress_vs_finite_difference(method: str) -> None:
    """Analytic periodic UKS forces and Cauchy stress match centered finite differences."""
    cell = _distorted_h2_cell(multiplicity=3)
    kpts = KPointSampling.gamma_centered((2, 1, 1))
    calc = Calculator(
        method,
        basis="sto-3g",
        device="cpu",
        energy_tolerance=1e-11,
        density_tolerance=1e-9,
    )
    res = calc.singlepoint(
        cell, properties=("energy", "forces", "stress"), kpoints=kpts
    )
    assert res.converged
    assert res.forces is not None and res.stress is not None

    # Translational invariance and stress symmetry.
    assert np.max(np.abs(np.sum(res.forces, axis=0))) < 1e-6
    assert np.max(np.abs(res.stress - res.stress.T)) < 1e-12

    # Atomic force centered FD check on atom 1 (x, z).
    h_pos = 2e-3
    for axis in (0, 2):
        coords_p = cell.positions.copy()
        coords_m = cell.positions.copy()
        coords_p[1, axis] += h_pos
        coords_m[1, axis] -= h_pos
        cell_p = Cell(
            atoms=[
                Atom(
                    1,
                    (
                        float(coords_p[0, 0]),
                        float(coords_p[0, 1]),
                        float(coords_p[0, 2]),
                    ),
                ),
                Atom(
                    1,
                    (
                        float(coords_p[1, 0]),
                        float(coords_p[1, 1]),
                        float(coords_p[1, 2]),
                    ),
                ),
            ],
            lattice=cell.lattice_matrix,
            charge=0,
            multiplicity=3,
        )
        cell_m = Cell(
            atoms=[
                Atom(
                    1,
                    (
                        float(coords_m[0, 0]),
                        float(coords_m[0, 1]),
                        float(coords_m[0, 2]),
                    ),
                ),
                Atom(
                    1,
                    (
                        float(coords_m[1, 0]),
                        float(coords_m[1, 1]),
                        float(coords_m[1, 2]),
                    ),
                ),
            ],
            lattice=cell.lattice_matrix,
            charge=0,
            multiplicity=3,
        )
        ep = calc.singlepoint(cell_p, properties=("energy",), kpoints=kpts).energy
        em = calc.singlepoint(cell_m, properties=("energy",), kpoints=kpts).energy
        fd_force = -(ep - em) / (2.0 * h_pos)
        assert abs(res.forces[1, axis] - fd_force) < 5e-5

    # Cauchy stress centered finite-strain check on xx and xz components.
    eta = 1e-3
    vol = cell.volume
    for a, b in ((0, 0), (0, 2)):
        eps = np.zeros((3, 3), dtype=np.float64)
        if a == b:
            eps[a, b] = eta
            denom = 2.0 * eta * vol
        else:
            eps[a, b] = 0.5 * eta
            eps[b, a] = 0.5 * eta
            denom = 2.0 * eta * vol
        ep = calc.singlepoint(
            _strain_cell(cell, eps), properties=("energy",), kpoints=kpts
        ).energy
        em = calc.singlepoint(
            _strain_cell(cell, -eps), properties=("energy",), kpoints=kpts
        ).energy
        fd_stress = (ep - em) / denom
        assert abs(res.stress[a, b] - fd_stress) < 5e-5


def test_periodic_uks_smeared_magnetic_bcc_li_free_energy_stress() -> None:
    """Fixed-spin smeared BCC Li doublet converges and satisfies Mermin stress FD parity."""
    cell = _bcc_li_cell(a=6.5, multiplicity=2)
    kpts = KPointSampling.monkhorst_pack((2, 2, 1))
    occ = OccupationMetadata.fermi_dirac(smearing_width_eh=0.01)
    calc = Calculator(
        "pbe-uks",
        basis="sto-3g",
        device="cpu",
        energy_tolerance=1e-10,
        density_tolerance=1e-8,
    )
    res = calc.singlepoint(
        cell, properties=("energy", "stress"), kpoints=kpts, occupations=occ
    )
    assert res.converged
    assert res.stress is not None
    assert res.periodic is not None
    out_occ = res.periodic.occupations
    assert out_occ.scheme == "fermi_dirac"
    assert (
        out_occ.entropy_contribution_eh is not None
        and out_occ.entropy_contribution_eh <= 0.0
    )
    assert res.periodic.energy_components is not None
    e_int = res.periodic.energy_components["internal"]
    e_ent = res.periodic.energy_components["entropy"]
    e_free = res.periodic.energy_components["free"]
    assert abs(e_free - (e_int + e_ent)) < 1e-11

    eta = 1e-3
    eps = np.zeros((3, 3), dtype=np.float64)
    eps[0, 0] = eta
    ep = calc.singlepoint(
        _strain_cell(cell, eps),
        properties=("energy",),
        kpoints=kpts,
        occupations=occ,
    ).energy
    em = calc.singlepoint(
        _strain_cell(cell, -eps),
        properties=("energy",),
        kpoints=kpts,
        occupations=occ,
    ).energy
    fd_sxx = (ep - em) / (2.0 * eta * cell.volume)
    assert abs(res.stress[0, 0] - fd_sxx) < 1e-4


@pytest.mark.parametrize("method", ["pbe-uks", "pbe0-uks"])
def test_periodic_uks_spin_resolved_bands_and_dos(method: str) -> None:
    """PeriodicState exposes spin-resolved alpha/beta bands and properly normalized DOS."""
    # Open-shell He+H doublet (N_alpha=2, N_beta=1) exercises two populated spin
    # channels with finite physical alpha/beta eigenvalues and genuine spin splitting.
    cell = _heh_doublet_cell(sep=2.0, a=6.0)
    kpts = KPointSampling.gamma_centered((2, 1, 1))
    calc = Calculator(
        method,
        basis="sto-3g",
        device="cpu",
        energy_tolerance=1e-10,
        density_tolerance=1e-8,
    )
    path = KPointSampling.band_path(
        [(0.0, 0.0, 0.0), (0.5, 0.0, 0.0)],
        points_per_segment=3,
    )
    with calc.converge_periodic_state(cell, kpoints=kpts) as state:
        assert state.spin_polarized is True
        bands = state.band_structure(path, compute_projections=True)
        assert bands.spin_polarized is True
        assert bands.n_kpoints == 4
        assert bands.n_bands == 4  # 2 spatial MOs * 2 spins
        assert bands.eigenvalues_alpha_eh.shape == (4, 2)
        assert bands.eigenvalues_beta_eh.shape == (4, 2)
        # Open-shell doublet has genuine alpha/beta spin splitting.
        assert (
            np.max(np.abs(bands.eigenvalues_alpha_eh - bands.eigenvalues_beta_eh))
            > 1e-2
        )
        assert bands.atom_projections is not None
        assert np.allclose(bands.atom_projections.sum(axis=2), 1.0, atol=1e-10)

        dos = state.density_of_states(
            sigma_eh=0.05,
            n_points=401,
            energy_window_eh=(-3.0, 3.0),
            projected=True,
        )
        assert dos.spin_polarized is True
        assert abs(dos.integrated_dos[-1] - 4.0) < 1e-3
        assert dos.projected_dos is not None
        assert np.allclose(dos.projected_dos.sum(axis=0), dos.total_dos, atol=1e-11)

    # Singlet UKS DOS matches RKS DOS identically.
    singlet = _h2_cell(multiplicity=1, bond=1.6, a=6.0)
    rks_name = method.replace("-uks", "-rks")
    e_grid = np.linspace(-1.5, 1.5, 101)
    with (
        Calculator(rks_name, basis="sto-3g", device="cpu").converge_periodic_state(
            singlet, kpoints=kpts
        ) as st_r,
        Calculator(method, basis="sto-3g", device="cpu").converge_periodic_state(
            singlet, kpoints=kpts
        ) as st_u,
    ):
        dos_r = st_r.density_of_states(e_grid, sigma_eh=0.05, projected=False)
        dos_u = st_u.density_of_states(e_grid, sigma_eh=0.05, projected=False)
        assert np.allclose(dos_u.total_dos, dos_r.total_dos, atol=1e-7)
        assert np.allclose(dos_u.integrated_dos, dos_r.integrated_dos, atol=1e-7)


@pytest.mark.skipif(
    not _has_cuda_periodic_uks(), reason="CUDA periodic UKS not available"
)
@pytest.mark.parametrize("method", ["pbe-uks", "r2scan-uks", "pbe0-uks"])
def test_periodic_uks_cuda_matches_cpu(method: str) -> None:
    """Real-GPU CUDA periodic UKS matches CPU energy, forces, stress, and bands."""
    cell = _distorted_h2_cell(multiplicity=3)
    kpts = KPointSampling.gamma_centered((2, 1, 1))
    cpu = Calculator(
        method,
        basis="sto-3g",
        device="cpu",
        energy_tolerance=1e-10,
        density_tolerance=1e-8,
    )
    cuda = Calculator(
        method,
        basis="sto-3g",
        device="cuda",
        energy_tolerance=1e-10,
        density_tolerance=1e-8,
    )
    rc = cpu.singlepoint(cell, properties=("energy", "forces", "stress"), kpoints=kpts)
    rg = cuda.singlepoint(cell, properties=("energy", "forces", "stress"), kpoints=kpts)
    assert rc.converged and rg.converged
    assert rc.forces is not None and rg.forces is not None
    assert rc.stress is not None and rg.stress is not None
    assert abs(rg.energy - rc.energy) < 1e-8
    assert np.max(np.abs(rg.forces - rc.forces)) < 1e-6
    assert np.max(np.abs(rg.stress - rc.stress)) < 1e-6

    path = [(0.0, 0.0, 0.0), (0.25, 0.0, 0.0)]
    with (
        cpu.converge_periodic_state(cell, kpoints=kpts) as st_c,
        cuda.converge_periodic_state(cell, kpoints=kpts) as st_g,
    ):
        bc = st_c.band_structure(path, compute_projections=True)
        bg = st_g.band_structure(path, compute_projections=True)
        assert np.max(np.abs(bg.eigenvalues_eh - bc.eigenvalues_eh)) < 1e-7
        assert bc.atom_projections is not None and bg.atom_projections is not None
        assert np.max(np.abs(bg.atom_projections - bc.atom_projections)) < 1e-6


@pytest.mark.skipif(
    not _has_cuda_periodic_uks(), reason="CUDA periodic UKS not available"
)
def test_periodic_uks_cuda_smeared_bcc_li_matches_cpu() -> None:
    """Real-GPU CUDA smeared magnetic BCC Li UKS matches CPU energy and stress."""
    cell = _bcc_li_cell(a=6.5, multiplicity=2)
    kpts = KPointSampling.monkhorst_pack((2, 2, 1))
    occ = OccupationMetadata.fermi_dirac(smearing_width_eh=0.01)
    cpu = Calculator(
        "pbe-uks",
        basis="sto-3g",
        device="cpu",
        energy_tolerance=1e-10,
        density_tolerance=1e-8,
    )
    cuda = Calculator(
        "pbe-uks",
        basis="sto-3g",
        device="cuda",
        energy_tolerance=1e-10,
        density_tolerance=1e-8,
    )
    rc = cpu.singlepoint(
        cell, properties=("energy", "stress"), kpoints=kpts, occupations=occ
    )
    rg = cuda.singlepoint(
        cell, properties=("energy", "stress"), kpoints=kpts, occupations=occ
    )
    assert rc.converged and rg.converged
    assert rc.stress is not None and rg.stress is not None
    assert abs(rg.energy - rc.energy) < 1e-8
    assert np.max(np.abs(rg.stress - rc.stress)) < 1e-6


def test_periodic_uks_make_supercell_multiplicity_scaling_and_force_constants() -> None:
    """Cell.make_supercell scales spin excess by supercell volume for magnetic UKS phonons."""
    cell_singlet = _h2_cell(a=6.0, bond=1.55, multiplicity=1)
    assert cell_singlet.make_supercell((2, 1, 1)).multiplicity == 1

    cell_doublet = _heh_doublet_cell(a=6.4, sep=1.9)
    sc_doublet = cell_doublet.make_supercell((2, 1, 1))
    assert sc_doublet.multiplicity == 3  # 1 + (2 - 1) * 2

    cell_triplet = _h2_cell(a=6.0, bond=1.65, multiplicity=3)
    sc_triplet = cell_triplet.make_supercell((2, 2, 1))
    assert sc_triplet.multiplicity == 9  # 1 + (3 - 1) * 4

    # Magnetic UKS supercell force constants succeed without spin-parity errors.
    calc = Calculator("pbe-uks", basis="sto-3g", device="cpu")
    fc = calc.periodic_force_constants(
        cell_doublet,
        supercell=(2, 1, 1),
        kpoints=KPointSampling.gamma(),
        step_bohr=1.0e-3,
    )
    assert fc.supercell.multiplicity == 3
    assert fc.force_constants.shape == (2, 4, 3, 3)
    assert np.all(np.isfinite(fc.force_constants))
