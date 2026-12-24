"""Periodic screened range-separated hybrid HSE06 (RKS & UKS, CPU & CUDA) tests."""

from __future__ import annotations

from fractions import Fraction
from typing import TYPE_CHECKING

import numpy as np
import pytest
from generativeqc import Atom, Calculator, Cell
from generativeqc.periodic import KPointSampling, OccupationMetadata
from generativeqc_compiler.method import MethodSpec, resolve_method

if TYPE_CHECKING:
    from collections.abc import Callable


def _cuda_periodic_available() -> bool:
    try:
        calc = Calculator("hse06-rks", basis="sto-3g", device="cuda")
    except (NotImplementedError, OSError, RuntimeError, ValueError):
        return False
    return bool(calc.capabilities.periodic and calc.capabilities.periodic.supported)


def _h2_cell(a: float = 6.0, bond: float = 1.4, multiplicity: int = 1) -> Cell:
    return Cell(
        lattice=np.diag([a, a, a]),
        atoms=[Atom(1, (0.0, 0.0, 0.0)), Atom(1, (0.0, 0.0, bond))],
        charge=0,
        multiplicity=multiplicity,
    )


def _heh_doublet_cell(a: float = 6.0, sep: float = 2.0) -> Cell:
    return Cell(
        lattice=np.diag([a, a, a]),
        atoms=[Atom(2, (0.0, 0.0, 0.0)), Atom(1, (0.0, 0.0, sep))],
        charge=0,
        multiplicity=2,
    )


def _cubic_h_metal_cell(a: float = 3.5, multiplicity: int = 2) -> Cell:
    return Cell(
        lattice=np.diag([a, a, a]),
        atoms=[Atom(1, (0.0, 0.0, 0.0))],
        charge=0,
        multiplicity=multiplicity,
    )


def _strained_cell(cell: Cell, eps: np.ndarray, sign: float) -> Cell:
    deform = np.eye(3) + sign * eps
    lat = cell.lattice @ deform.T
    atoms = []
    for at in cell.atoms:
        pos = deform @ np.array(at.position, dtype=np.float64)
        atoms.append(
            Atom(at.atomic_number, (float(pos[0]), float(pos[1]), float(pos[2])))
        )
    return Cell(
        lattice=lat,
        atoms=atoms,
        charge=cell.charge,
        multiplicity=cell.multiplicity,
    )


def test_periodic_hse06_capabilities_and_omega_identity() -> None:
    """HSE06 advertises full periodic capabilities, includes omega in MethodIR identity, and fails closed on molecules."""
    for method in ("hse06-rks", "hse06-uks"):
        calc = Calculator(method, basis="sto-3g", device="cpu")
        assert calc.capabilities.supported_properties == frozenset()
        pc = calc.capabilities.periodic
        assert pc is not None
        assert pc.supported is True
        assert pc.supports_exact_exchange is True
        assert pc.supports_kpoints is True
        assert pc.supports_metallic_occupations is True
        assert pc.supported_properties == frozenset({"energy", "forces", "stress"})

    # Verify range_omega is part of canonical MethodIR identity and shifts the periodic energy.
    ir_011 = resolve_method("HSE06", spin="unpolarized")
    spec_020 = MethodSpec(
        "HSE-OMEGA-020",
        (
            ("GGA_X_WPBEH_0", Fraction(1)),
            ("GGA_X_WPBEH", Fraction(-1, 4)),
            ("GGA_C_PBE", Fraction(1)),
        ),
        short_range_exchange=Fraction(1, 4),
        range_omega=Fraction(1, 5),
    )
    ir_020 = resolve_method(spec_020, spin="unpolarized")
    assert ir_011.identity != ir_020.identity

    cell = _h2_cell(a=6.0, bond=1.4)
    res_011 = Calculator(ir_011, basis="sto-3g", device="cpu").singlepoint(cell)
    res_020 = Calculator(ir_020, basis="sto-3g", device="cpu").singlepoint(cell)
    assert res_011.converged and res_020.converged
    assert abs(res_011.energy - res_020.energy) > 1.0e-3

    # Molecular HSE06 is not admitted by the molecular DftMethod; verify honest fail-closed behavior.
    mol = [Atom(1, (0.0, 0.0, 0.0)), Atom(1, (0.0, 0.0, 1.4))]
    with pytest.raises(NotImplementedError):
        Calculator("hse06-rks", basis="sto-3g", device="cpu").singlepoint(mol)


@pytest.mark.parametrize(
    ("kpoints", "pyscf_ref"),
    [
        # PySCF 2.14.0 GDF KRKS(xc='hse06', exxdiv=None, BeckeGrids(L5), prec=1e-12)
        # plus the exact finite G=0 short-range exchange integral
        # -(ax / N_k) * pi / (V * omega^2) with ax=0.25, V=216 Bohr^3, omega=0.11:
        #   Gamma:  -1.1482394570 - 0.3005042599 = -1.4487437169 Eh
        #   2x1x1:  -1.1644949574 - 0.1502521300 = -1.3147470874 Eh
        (None, -1.4487437169),
        (KPointSampling.gamma_centered((2, 1, 1)), -1.3147470874),
    ],
)
def test_periodic_hse06_rks_pyscf_parity(
    kpoints: KPointSampling | None, pyscf_ref: float
) -> None:
    """CPU periodic hse06-rks matches independent PySCF 2.14.0 GDF KRKS(xc='hse06') + exact G=0 integral."""
    cell = _h2_cell(a=6.0, bond=1.4)
    calc = Calculator("hse06-rks", basis="sto-3g", device="cpu")
    res = calc.singlepoint(cell, kpoints=kpoints)
    assert res.converged
    assert res.energy == pytest.approx(pyscf_ref, abs=1.0e-3)


def test_periodic_hse06_uks_pyscf_and_spin_paired_parity() -> None:
    """CPU periodic hse06-uks matches PySCF 2.14.0 GDF KUKS(xc='hse06') + exact G=0 on triplet H2 and matches hse06-rks on singlet."""
    kpts = KPointSampling.gamma_centered((2, 1, 1))

    # Open-shell triplet H2 (2 alpha, 0 beta per unit cell) vs independent PySCF 2.14.0
    # KUKS(xc='hse06', exxdiv=None, BeckeGrids(L5), prec=1e-12) = -0.5558329082 Eh
    # plus exact G=0 integral -(0.5 * 0.25) * (2/2) * pi/(216 * 0.11^2) = -0.1502521739 Eh
    # -> -0.7060850821 Eh.
    triplet = _h2_cell(a=6.0, bond=1.6, multiplicity=3)
    res_t = Calculator("hse06-uks", basis="sto-3g", device="cpu").singlepoint(
        triplet, kpoints=kpts
    )
    assert res_t.converged
    assert res_t.energy == pytest.approx(-0.7060850821, abs=1.0e-3)

    # Spin-paired singlet hse06-uks == hse06-rks to tight precision on energy, forces, and stress.
    singlet = _h2_cell(a=6.0, bond=1.5, multiplicity=1)
    rks = Calculator("hse06-rks", basis="sto-3g", device="cpu").singlepoint(
        singlet, properties=("energy", "forces", "stress"), kpoints=kpts
    )
    uks = Calculator("hse06-uks", basis="sto-3g", device="cpu").singlepoint(
        singlet, properties=("energy", "forces", "stress"), kpoints=kpts
    )
    assert rks.converged and uks.converged
    assert uks.energy == pytest.approx(rks.energy, abs=1.0e-10)
    assert rks.forces is not None and uks.forces is not None
    assert rks.stress is not None and uks.stress is not None
    np.testing.assert_allclose(uks.forces, rks.forces, atol=1.0e-8)
    np.testing.assert_allclose(uks.stress, rks.stress, atol=1.0e-8)


def test_periodic_hse06_nonuniform_kmesh_admitted() -> None:
    """Screened short-range HSE06 has a finite G=0 limit and admits non-uniform explicit k-meshes."""
    cell = _h2_cell(a=6.0, bond=1.4)
    nonuniform = KPointSampling.explicit(
        [(0.0, 0.0, 0.0), (0.25, 0.1, 0.0), (0.5, 0.2, 0.1)],
        weights=[0.2, 0.5, 0.3],
    )
    res = Calculator("hse06-rks", basis="sto-3g", device="cpu").singlepoint(
        cell, properties=("energy", "forces", "stress"), kpoints=nonuniform
    )
    assert res.converged
    assert np.isfinite(res.energy)
    assert res.forces is not None and np.all(np.isfinite(res.forces))
    assert res.stress is not None and np.all(np.isfinite(res.stress))

    # Contrast: global hybrid pbe0-rks still fails closed on non-uniform k-meshes (Madelung).
    with pytest.raises(
        (RuntimeError, ValueError, NotImplementedError), match="uniform"
    ):
        Calculator("pbe0-rks", basis="sto-3g", device="cpu").singlepoint(
            cell, kpoints=nonuniform
        )


@pytest.mark.parametrize(
    ("method", "multiplicity", "bond"),
    [
        ("hse06-rks", 1, 1.55),
        ("hse06-uks", 3, 1.65),
    ],
)
def test_periodic_hse06_analytic_forces_and_stress_fd(
    method: str, multiplicity: int, bond: float
) -> None:
    """Analytic periodic HSE06 forces and Cauchy stress match centered finite differences."""
    kpts = KPointSampling.gamma_centered((2, 1, 1))
    cell = _h2_cell(a=6.0, bond=bond, multiplicity=multiplicity)
    calc = Calculator(
        method,
        basis="sto-3g",
        device="cpu",
        energy_tolerance=1.0e-11,
        density_tolerance=1.0e-8,
    )
    res = calc.singlepoint(
        cell, properties=("energy", "forces", "stress"), kpoints=kpts
    )
    assert res.converged
    assert res.forces is not None and res.stress is not None

    # Force FD on atom 1 z-component (non-zero along bond axis).
    h_r = 1.0e-3
    cell_p = _h2_cell(a=6.0, bond=bond + h_r, multiplicity=multiplicity)
    cell_m = _h2_cell(a=6.0, bond=bond - h_r, multiplicity=multiplicity)
    ep = calc.singlepoint(cell_p, kpoints=kpts).energy
    em = calc.singlepoint(cell_m, kpoints=kpts).energy
    fz_fd = -(ep - em) / (2.0 * h_r)
    assert res.forces[1, 2] == pytest.approx(fz_fd, abs=5.0e-5)
    # Net translational force sums to zero.
    np.testing.assert_allclose(res.forces.sum(axis=0), 0.0, atol=1.0e-7)

    # Stress FD on diagonal (zz) and off-diagonal (xz) components.
    h_s = 1.0e-3
    vol = cell.volume
    for a_idx, b_idx in ((2, 2), (0, 2)):
        eps = np.zeros((3, 3), dtype=np.float64)
        eps[a_idx, b_idx] = 0.5 * h_s
        eps[b_idx, a_idx] += 0.5 * h_s
        sp = calc.singlepoint(_strained_cell(cell, eps, +1.0), kpoints=kpts).energy
        sm = calc.singlepoint(_strained_cell(cell, eps, -1.0), kpoints=kpts).energy
        s_fd = (sp - sm) / (2.0 * h_s * vol)
        assert res.stress[a_idx, b_idx] == pytest.approx(s_fd, abs=1.0e-4)


def test_periodic_hse06_smeared_metallic_stress_fd() -> None:
    """Smeared magnetic metallic simple-cubic H with hse06-uks matches Mermin free-energy Cauchy stress FD."""
    cell = _cubic_h_metal_cell(a=3.5, multiplicity=2)
    kpts = KPointSampling.gamma_centered((2, 1, 1))
    occ = OccupationMetadata.fermi_dirac(smearing_width_eh=0.02)
    calc = Calculator(
        "hse06-uks",
        basis="sto-3g",
        device="cpu",
        energy_tolerance=1.0e-11,
        density_tolerance=1.0e-8,
    )
    res = calc.singlepoint(
        cell, properties=("energy", "stress"), kpoints=kpts, occupations=occ
    )
    assert res.converged and res.stress is not None
    assert res.periodic is not None and res.periodic.energy_components is not None
    assert "entropy" in res.periodic.energy_components

    h_s = 1.0e-3
    vol = cell.volume
    ep = calc.singlepoint(
        _cubic_h_metal_cell(a=3.5 * (1.0 + h_s), multiplicity=2),
        kpoints=kpts,
        occupations=occ,
    ).energy
    em = calc.singlepoint(
        _cubic_h_metal_cell(a=3.5 * (1.0 - h_s), multiplicity=2),
        kpoints=kpts,
        occupations=occ,
    ).energy
    trace_fd = (ep - em) / (2.0 * h_s * vol)
    assert float(np.trace(res.stress)) == pytest.approx(trace_fd, abs=1.5e-4)


def test_periodic_hse06_bands_and_dos() -> None:
    """Non-SCF periodic band structure, DOS, and Mulliken PDOS work for hse06-rks and spin-resolved hse06-uks."""
    # 1. Closed-shell hse06-rks on a non-uniform SCF k-mesh
    cell_r = _h2_cell(a=6.0, bond=1.4)
    scf_kpts = KPointSampling.explicit(
        [(0.0, 0.0, 0.0), (0.25, 0.0, 0.0)], weights=[0.4, 0.6]
    )
    path = KPointSampling.band_path(
        [(0.0, 0.0, 0.0), (0.5, 0.0, 0.0)],
        points_per_segment=3,
    )
    with Calculator("hse06-rks", basis="sto-3g", device="cpu").converge_periodic_state(
        cell_r, kpoints=scf_kpts
    ) as state:
        assert not state.spin_polarized
        bands = state.band_structure(path, compute_projections=True)
        assert bands.n_kpoints == 4
        assert bands.eigenvalues_eh.shape[0] == 4
        assert bands.atom_projections is not None
        np.testing.assert_allclose(
            bands.atom_projections.sum(axis=-1), 1.0, atol=1.0e-6
        )
        dos = state.density_of_states(
            energies_eh=np.linspace(-1.0, 1.0, 21), sigma_eh=0.05, projected=True
        )
        assert not dos.spin_polarized
        assert dos.projected_dos is not None
        np.testing.assert_allclose(
            dos.projected_dos.sum(axis=0), dos.total_dos, atol=1.0e-6
        )

    # 2. Spin-polarized open-shell He+H doublet with hse06-uks
    cell_u = _heh_doublet_cell(a=6.0, sep=2.0)
    kpts_u = KPointSampling.gamma_centered((2, 1, 1))
    with Calculator("hse06-uks", basis="sto-3g", device="cpu").converge_periodic_state(
        cell_u, kpoints=kpts_u
    ) as state_u:
        assert state_u.spin_polarized
        bands_u = state_u.band_structure(path, compute_projections=True)
        assert bands_u.spin_polarized
        assert bands_u.eigenvalues_alpha_eh is not None
        assert bands_u.eigenvalues_beta_eh is not None
        assert bands_u.eigenvalues_alpha_eh.shape == bands_u.eigenvalues_beta_eh.shape
        assert not np.allclose(
            bands_u.eigenvalues_alpha_eh, bands_u.eigenvalues_beta_eh, atol=1.0e-3
        )
        assert bands_u.atom_projections is not None
        np.testing.assert_allclose(
            bands_u.atom_projections.sum(axis=-1), 1.0, atol=1.0e-6
        )
        dos_u = state_u.density_of_states(
            energies_eh=np.linspace(-1.5, 1.5, 31), sigma_eh=0.05, projected=True
        )
        assert dos_u.spin_polarized
        assert dos_u.projected_dos is not None
        np.testing.assert_allclose(
            dos_u.projected_dos.sum(axis=0), dos_u.total_dos, atol=1.0e-6
        )


@pytest.mark.parametrize(
    ("method", "cell_fn"),
    [
        ("hse06-rks", lambda: _h2_cell(a=6.0, bond=1.55, multiplicity=1)),
        ("hse06-uks", lambda: _heh_doublet_cell(a=6.0, sep=2.0)),
    ],
)
def test_periodic_hse06_cuda_parity(method: str, cell_fn: Callable[[], Cell]) -> None:
    """Real-GPU CUDA periodic HSE06 matches CPU on energy, forces, stress, bands, and Mulliken PDOS."""
    if not _cuda_periodic_available():
        pytest.skip("CUDA periodic HSE06 runtime unavailable")
    cell = cell_fn()
    kpts = KPointSampling.gamma_centered((2, 1, 1))
    path = KPointSampling.band_path(
        [(0.0, 0.0, 0.0), (0.5, 0.0, 0.0)],
        points_per_segment=3,
    )

    calc_cpu = Calculator(method, basis="sto-3g", device="cpu")
    calc_gpu = Calculator(method, basis="sto-3g", device="cuda")

    res_cpu = calc_cpu.singlepoint(
        cell, properties=("energy", "forces", "stress"), kpoints=kpts
    )
    res_gpu = calc_gpu.singlepoint(
        cell, properties=("energy", "forces", "stress"), kpoints=kpts
    )
    assert res_cpu.converged and res_gpu.converged
    assert res_gpu.energy == pytest.approx(res_cpu.energy, abs=1.0e-8)
    assert res_cpu.forces is not None and res_gpu.forces is not None
    assert res_cpu.stress is not None and res_gpu.stress is not None
    np.testing.assert_allclose(res_gpu.forces, res_cpu.forces, atol=1.0e-6)
    np.testing.assert_allclose(res_gpu.stress, res_cpu.stress, atol=1.0e-6)

    with (
        calc_cpu.converge_periodic_state(cell, kpoints=kpts) as st_cpu,
        calc_gpu.converge_periodic_state(cell, kpoints=kpts) as st_gpu,
    ):
        b_cpu = st_cpu.band_structure(path, compute_projections=True)
        b_gpu = st_gpu.band_structure(path, compute_projections=True)
        np.testing.assert_allclose(
            b_gpu.eigenvalues_eh, b_cpu.eigenvalues_eh, atol=1.0e-7
        )
        assert b_cpu.atom_projections is not None and b_gpu.atom_projections is not None
        np.testing.assert_allclose(
            b_gpu.atom_projections, b_cpu.atom_projections, atol=1.0e-6
        )


def test_periodic_hse06_cuda_smeared_metal_parity() -> None:
    """Real-GPU CUDA smeared magnetic simple-cubic H hse06-uks matches CPU on energy and stress."""
    if not _cuda_periodic_available():
        pytest.skip("CUDA periodic HSE06 runtime unavailable")
    cell = _cubic_h_metal_cell(a=3.5, multiplicity=2)
    kpts = KPointSampling.gamma_centered((2, 1, 1))
    occ = OccupationMetadata.fermi_dirac(smearing_width_eh=0.02)

    res_cpu = Calculator("hse06-uks", basis="sto-3g", device="cpu").singlepoint(
        cell, properties=("energy", "stress"), kpoints=kpts, occupations=occ
    )
    res_gpu = Calculator("hse06-uks", basis="sto-3g", device="cuda").singlepoint(
        cell, properties=("energy", "stress"), kpoints=kpts, occupations=occ
    )
    assert res_cpu.converged and res_gpu.converged
    assert res_gpu.energy == pytest.approx(res_cpu.energy, abs=1.0e-8)
    assert res_cpu.stress is not None and res_gpu.stress is not None
    np.testing.assert_allclose(res_gpu.stress, res_cpu.stress, atol=1.0e-6)
