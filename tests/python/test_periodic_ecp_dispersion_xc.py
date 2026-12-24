"""Tests for Slice 4 (Phase P3.1/P3.3): periodic ECPs, periodic D3/D4 dispersion,
and general compiler-imported semilocal/hybrid periodic DFT on CPU and CUDA."""

from __future__ import annotations

import generativeqc as gqc
import numpy as np
import pytest
from generativeqc.ecp import load_ecp_basis
from generativeqc.periodic import Cell, KPointSampling

pytestmark = [pytest.mark.filterwarnings("ignore::UserWarning")]


def _cuda_periodic_available() -> bool:
    try:
        calc = gqc.Calculator("pbe-rks", basis="sto-3g", device="cuda")
    except (RuntimeError, NotImplementedError, ValueError, OSError):
        return False
    return bool(calc.capabilities.periodic.supported)


def _silicon_ecp_cell(a: float = 12.0, *, distorted: bool = False) -> Cell:
    """Periodic SiH4 crystal cell (Si with ecp_core=10 in lanl2dz + H atoms)."""
    if distorted:
        lattice = (
            (a, 0.20, 0.0),
            (0.0, a + 0.15, 0.0),
            (0.0, 0.0, a - 0.10),
        )
        atoms = (
            ("Si", (0.0, 0.0, 0.0)),
            ("H", (1.70, 1.55, 1.60)),
            ("H", (1.60, -1.60, -1.60)),
            ("H", (-1.60, 1.60, -1.60)),
            ("H", (-1.60, -1.60, 1.60)),
        )
    else:
        lattice = ((a, 0.0, 0.0), (0.0, a, 0.0), (0.0, 0.0, a))
        atoms = (
            ("Si", (0.0, 0.0, 0.0)),
            ("H", (1.60, 1.60, 1.60)),
            ("H", (1.60, -1.60, -1.60)),
            ("H", (-1.60, 1.60, -1.60)),
            ("H", (-1.60, -1.60, 1.60)),
        )
    return Cell(atoms=atoms, lattice=lattice)


def _h2_cell(a: float = 6.2, *, distorted: bool = True) -> Cell:
    """Compact asymmetric 2-atom H2 cell for fast k-point/FD verification."""
    if distorted:
        lattice = (
            (a, 0.25, 0.0),
            (0.0, a + 0.15, 0.0),
            (0.0, 0.0, a - 0.10),
        )
        atoms = (("H", (0.10, 0.15, 0.05)), ("H", (1.65, 0.40, 0.25)))
    else:
        lattice = ((a, 0.0, 0.0), (0.0, a, 0.0), (0.0, 0.0, a))
        atoms = (("H", (0.0, 0.0, 0.0)), ("H", (1.45, 0.0, 0.0)))
    return Cell(atoms=atoms, lattice=lattice)


def _he_h_doublet_cell(a: float = 6.5) -> Cell:
    """Open-shell doublet He+H cell for periodic UKS tests."""
    return Cell(
        atoms=(("He", (0.0, 0.0, 0.0)), ("H", (2.2, 0.3, 0.2))),
        lattice=((a, 0.2, 0.0), (0.0, a + 0.1, 0.0), (0.0, 0.0, a - 0.1)),
        multiplicity=2,
    )


def _strain_cell(cell: Cell, eps: np.ndarray) -> Cell:
    """Apply homogeneous strain r -> (I + eps) r to lattice and atom coordinates."""
    mat = np.eye(3) + eps
    lat = np.asarray(cell.lattice, dtype=float) @ mat.T
    atoms = tuple(
        (
            atom.atomic_number,
            tuple((np.asarray(atom.position, dtype=float) @ mat.T).tolist()),
        )
        for atom in cell.atoms
    )
    return Cell(
        atoms=atoms,
        lattice=tuple(tuple(row.tolist()) for row in lat),
        charge=cell.charge,
        multiplicity=cell.multiplicity,
    )


def _displace_cell(cell: Cell, atom_idx: int, axis: int, delta: float) -> Cell:
    atoms = []
    for idx, atom in enumerate(cell.atoms):
        pos = list(atom.position)
        if idx == atom_idx:
            pos[axis] += delta
        atoms.append((atom.atomic_number, tuple(pos)))
    return Cell(
        atoms=tuple(atoms),
        lattice=cell.lattice,
        charge=cell.charge,
        multiplicity=cell.multiplicity,
    )


# ---------------------------------------------------------------------------
# Part 4a: Periodic ECPs (local + semilocal nonlocal projectors)
# ---------------------------------------------------------------------------


def test_periodic_ecp_pyscf_parity_and_derivatives() -> None:
    """Verify periodic ECP (SiH4 with lanl2dz) against PySCF PBC ECP and FD forces/stress."""
    cell = _silicon_ecp_cell(a=12.0, distorted=True)
    kpts = KPointSampling.monkhorst_pack((2, 1, 1))
    calc = gqc.Calculator(
        "pbe-rks",
        basis=load_ecp_basis("lanl2dz"),
        device="cpu",
        energy_tolerance=1e-10,
        density_tolerance=1e-8,
    )
    res = calc.singlepoint(
        cell, kpoints=kpts, properties=("energy", "forces", "stress")
    )
    assert res.converged
    assert res.forces is not None and res.forces.shape == (5, 3)
    assert res.stress is not None and res.stress.shape == (3, 3)
    # Translational invariance of ECP + electronic forces.
    assert np.max(np.abs(res.forces.sum(axis=0))) < 1e-6
    # Symmetric Cauchy stress.
    assert np.allclose(res.stress, res.stress.T, atol=1e-10)

    # Centered finite-difference check of atomic force on ECP Si center (atom 0, x-axis).
    dh = 1.0e-3
    e_plus = calc.singlepoint(
        _displace_cell(cell, 0, 0, dh), kpoints=kpts, properties=("energy",)
    ).energy
    e_minus = calc.singlepoint(
        _displace_cell(cell, 0, 0, -dh), kpoints=kpts, properties=("energy",)
    ).energy
    fd_force = -(e_plus - e_minus) / (2.0 * dh)
    assert abs(res.forces[0, 0] - fd_force) < 1.0e-5

    # Centered finite-difference check of diagonal & shear Cauchy stress.
    de = 1.0e-4
    vol = abs(float(np.linalg.det(np.asarray(cell.lattice, dtype=float))))
    for a, b in ((0, 0), (0, 1)):
        eps = np.zeros((3, 3))
        if a == b:
            eps[a, a] = de
        else:
            eps[a, b] = 0.5 * de
            eps[b, a] = 0.5 * de
        ep = calc.singlepoint(
            _strain_cell(cell, eps), kpoints=kpts, properties=("energy",)
        ).energy
        em = calc.singlepoint(
            _strain_cell(cell, -eps), kpoints=kpts, properties=("energy",)
        ).energy
        fd_stress = (ep - em) / (2.0 * de * vol)
        assert abs(res.stress[a, b] - fd_stress) < 1.0e-5

    # Independent PySCF PBC ECP oracle (if pyscf is installed).
    pyscf_pbc = pytest.importorskip("pyscf.pbc.gto")
    pyscf_dft = pytest.importorskip("pyscf.pbc.dft")
    pcell = pyscf_pbc.Cell()
    pcell.atom = [(a.atomic_number, a.position) for a in cell.atoms]
    pcell.a = np.asarray(cell.lattice, dtype=float)
    pcell.unit = "Bohr"
    pcell.basis = "lanl2dz"
    pcell.ecp = "lanl2dz"
    pcell.verbose = 0
    pcell.build()
    scaled_kpts = np.asarray(kpts.kpoints_fractional, dtype=float)
    abs_kpts = pcell.get_abs_kpts(scaled_kpts)
    mf = pyscf_dft.KRKS(pcell, abs_kpts).rs_density_fit(auxbasis="weigend")
    mf.xc = "pbe,pbe"
    mf.conv_tol = 1e-10
    e_pyscf = float(mf.kernel())
    assert abs(res.energy - e_pyscf) < 5.0e-4


# ---------------------------------------------------------------------------
# Part 4b: Periodic DFT+D3(BJ), D3(0), and DFT+D4-EEQ dispersion
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("method", ["pbe-d3(bj)-rks", "pbe-d3(0)-rks", "pbe-d4-rks"])
def test_periodic_dispersion_energy_forces_stress_fd(method: str) -> None:
    """Verify periodic D3(BJ), D3(0), and D4-EEQ energy, forces, and Cauchy stress vs FD."""
    cell = _h2_cell(a=5.8, distorted=True)
    kpts = KPointSampling.monkhorst_pack((2, 1, 1))
    calc_disp = gqc.Calculator(
        method,
        basis="sto-3g",
        device="cpu",
        energy_tolerance=1e-10,
        density_tolerance=1e-8,
    )
    calc_bare = gqc.Calculator(
        "pbe-rks",
        basis="sto-3g",
        device="cpu",
        energy_tolerance=1e-10,
        density_tolerance=1e-8,
    )
    assert calc_disp.capabilities.periodic.supported
    assert calc_disp.capabilities.periodic.supports_kpoints

    res = calc_disp.singlepoint(
        cell, kpoints=kpts, properties=("energy", "forces", "stress")
    )
    bare = calc_bare.singlepoint(cell, kpoints=kpts, properties=("energy",))
    assert res.converged
    # Dispersion must strictly lower (stabilize) the periodic total energy.
    assert res.energy < bare.energy - 1e-5
    assert res.forces is not None and res.forces.shape == (2, 3)
    assert res.stress is not None and res.stress.shape == (3, 3)
    assert np.max(np.abs(res.forces.sum(axis=0))) < 1e-6
    assert np.allclose(res.stress, res.stress.T, atol=1e-10)

    # Centered FD check of atomic force.
    dh = 1.0e-3
    ep = calc_disp.singlepoint(
        _displace_cell(cell, 1, 0, dh), kpoints=kpts, properties=("energy",)
    ).energy
    em = calc_disp.singlepoint(
        _displace_cell(cell, 1, 0, -dh), kpoints=kpts, properties=("energy",)
    ).energy
    assert abs(res.forces[1, 0] - (-(ep - em) / (2.0 * dh))) < 1.0e-4

    # Centered FD check of diagonal and shear Cauchy stress.
    de = 1.0e-4
    vol = abs(float(np.linalg.det(np.asarray(cell.lattice, dtype=float))))
    for a, b in ((0, 0), (0, 1)):
        eps = np.zeros((3, 3))
        if a == b:
            eps[a, a] = de
        else:
            eps[a, b] = 0.5 * de
            eps[b, a] = 0.5 * de
        e_p = calc_disp.singlepoint(
            _strain_cell(cell, eps), kpoints=kpts, properties=("energy",)
        ).energy
        e_m = calc_disp.singlepoint(
            _strain_cell(cell, -eps), kpoints=kpts, properties=("energy",)
        ).energy
        fd_stress = (e_p - e_m) / (2.0 * de * vol)
        assert abs(res.stress[a, b] - fd_stress) < 1.0e-4


def test_periodic_d4_uks_heteronuclear_eeq_stress_fd() -> None:
    """Verify heteronuclear periodic D4-EEQ UKS (nonzero EEQ charges!) forces and stress vs FD."""
    cell = _he_h_doublet_cell(a=6.0)
    calc = gqc.Calculator(
        "pbe-d4-uks",
        basis="sto-3g",
        device="cpu",
        energy_tolerance=1e-10,
        density_tolerance=1e-8,
    )
    assert calc.capabilities.periodic.supported
    res = calc.singlepoint(cell, properties=("energy", "forces", "stress"))
    assert res.converged
    assert res.forces is not None and res.stress is not None

    dh = 1.0e-3
    ep = calc.singlepoint(_displace_cell(cell, 1, 0, dh), properties=("energy",)).energy
    em = calc.singlepoint(
        _displace_cell(cell, 1, 0, -dh), properties=("energy",)
    ).energy
    assert abs(res.forces[1, 0] - (-(ep - em) / (2.0 * dh))) < 1.0e-4

    de = 1.0e-4
    vol = abs(float(np.linalg.det(np.asarray(cell.lattice, dtype=float))))
    eps = np.zeros((3, 3))
    eps[0, 1] = eps[1, 0] = 0.5 * de
    e_p = calc.singlepoint(_strain_cell(cell, eps), properties=("energy",)).energy
    e_m = calc.singlepoint(_strain_cell(cell, -eps), properties=("energy",)).energy
    assert abs(res.stress[0, 1] - (e_p - e_m) / (2.0 * de * vol)) < 1.0e-4


# ---------------------------------------------------------------------------
# Part 4c: General compiler-imported semilocal & global-hybrid functionals
# ---------------------------------------------------------------------------


def test_periodic_general_xc_capabilities_and_fail_closed() -> None:
    """Verify broadened periodic DFT capability discovery and fail-closed exclusions."""
    for method in (
        "lda-rks",
        "lda-uks",
        "blyp-rks",
        "bp86-rks",
        "scan-rks",
        "b3lyp-rks",
        "b3lyp-uks",
        "b3lyp-d3(bj)-rks",
        "b3lyp-d4-rks",
        "pbe0-d4-rks",
        "r2scan-d4-rks",
        "libxc:GGA_X_PBE_SOL",
    ):
        calc = gqc.Calculator(method, basis="sto-3g", device="cpu")
        assert calc.capabilities.periodic.supported, f"{method} should support periodic"
        assert calc.capabilities.periodic.supports_kpoints

    # Methods outside periodic admission (VV10, CAM range-separated, composite 3c gCP)
    # must continue to fail closed cleanly.
    cell = _h2_cell()
    for unsupported, basis in (
        ("cam-b3lyp-rks", "sto-3g"),
        ("wb97m-v-rks", "sto-3g"),
        ("r2scan-3c-rks", None),
    ):
        calc = gqc.Calculator(unsupported, basis=basis, device="cpu")
        assert not calc.capabilities.periodic.supported
        with pytest.raises(NotImplementedError):
            calc.singlepoint(cell, properties=("energy",))


@pytest.mark.parametrize(
    ("method", "pyscf_xc", "is_hybrid"),
    [
        ("lda-rks", "lda,pw", False),
        ("blyp-rks", "blyp", False),
        ("scan-rks", "scan", False),
        ("b3lyp-rks", "b3lyp", True),
    ],
)
def test_periodic_general_xc_pyscf_parity_and_fd(
    method: str, pyscf_xc: str, is_hybrid: bool
) -> None:
    """Verify LDA, BLYP, SCAN (mGGA), and B3LYP (global hybrid ax=0.20) vs PySCF and FD."""
    cell = _h2_cell(a=6.2, distorted=True)
    kpts = KPointSampling.monkhorst_pack((2, 1, 1))
    calc = gqc.Calculator(
        method,
        basis="sto-3g",
        device="cpu",
        energy_tolerance=1e-10,
        density_tolerance=1e-8,
    )
    assert calc.capabilities.periodic.supports_exact_exchange is is_hybrid
    res = calc.singlepoint(
        cell, kpoints=kpts, properties=("energy", "forces", "stress")
    )
    assert res.converged
    assert res.forces is not None and res.stress is not None

    # Centered FD check of force & diagonal stress.
    dh = 1.0e-3
    ep = calc.singlepoint(
        _displace_cell(cell, 1, 0, dh), kpoints=kpts, properties=("energy",)
    ).energy
    em = calc.singlepoint(
        _displace_cell(cell, 1, 0, -dh), kpoints=kpts, properties=("energy",)
    ).energy
    assert abs(res.forces[1, 0] - (-(ep - em) / (2.0 * dh))) < 1.0e-4

    de = 1.0e-4
    vol = abs(float(np.linalg.det(np.asarray(cell.lattice, dtype=float))))
    eps = np.zeros((3, 3))
    eps[0, 0] = de
    e_p = calc.singlepoint(
        _strain_cell(cell, eps), kpoints=kpts, properties=("energy",)
    ).energy
    e_m = calc.singlepoint(
        _strain_cell(cell, -eps), kpoints=kpts, properties=("energy",)
    ).energy
    assert abs(res.stress[0, 0] - (e_p - e_m) / (2.0 * de * vol)) < 1.5e-4

    # Independent PySCF KRKS parity check.
    pyscf_pbc = pytest.importorskip("pyscf.pbc.gto")
    pyscf_dft = pytest.importorskip("pyscf.pbc.dft")
    pcell = pyscf_pbc.Cell()
    pcell.atom = [(a.atomic_number, a.position) for a in cell.atoms]
    pcell.a = np.asarray(cell.lattice, dtype=float)
    pcell.unit = "Bohr"
    pcell.basis = "sto-3g"
    pcell.verbose = 0
    pcell.build()
    abs_kpts = pcell.get_abs_kpts(np.asarray(kpts.kpoints_fractional, dtype=float))
    mf = pyscf_dft.KRKS(pcell, abs_kpts).density_fit()
    mf.xc = pyscf_xc
    if is_hybrid:
        mf.exxdiv = "ewald"
    mf.conv_tol = 1e-10
    e_pyscf = float(mf.kernel())
    assert abs(res.energy - e_pyscf) < 2.0e-3


def test_periodic_b3lyp_uks_and_bands() -> None:
    """Verify open-shell B3LYP-UKS (ax=0.20) forces/stress and non-SCF band structure."""
    cell = _he_h_doublet_cell(a=6.4)
    kpts = KPointSampling.monkhorst_pack((2, 1, 1))
    calc = gqc.Calculator(
        "b3lyp-uks",
        basis="sto-3g",
        device="cpu",
        energy_tolerance=1e-10,
        density_tolerance=1e-8,
    )
    res = calc.singlepoint(
        cell, kpoints=kpts, properties=("energy", "forces", "stress")
    )
    assert res.converged
    band_kpts = KPointSampling.band_path(
        ((0.0, 0.0, 0.0), (0.5, 0.0, 0.0)), points_per_segment=3
    )
    with calc.converge_periodic_state(cell, kpoints=kpts) as state:
        bands = state.band_structure(band_kpts)
    assert bands.eigenvalues_alpha_eh is not None
    assert bands.eigenvalues_beta_eh is not None
    assert bands.eigenvalues_alpha_eh.shape[0] == 4
    assert np.all(np.isfinite(bands.eigenvalues_alpha_eh))
    assert np.all(np.isfinite(bands.eigenvalues_beta_eh))


def test_periodic_dispersion_memory_budget_and_smearing_diagnostics() -> None:
    """Verify periodic dispersion honors memory budget and smeared energy_components."""
    cell = _h2_cell(a=6.2)
    with pytest.raises(RuntimeError, match=r"GENERATIVEQC error 7|maximum_bytes"):
        gqc.Calculator(
            "pbe-d3(bj)-rks",
            basis="sto-3g",
            device="cpu",
            dispersion_memory_budget_bytes=1,
        ).singlepoint(cell)
    with pytest.raises(RuntimeError, match=r"GENERATIVEQC error 7|maximum_bytes"):
        gqc.Calculator(
            "pbe-d4-rks",
            basis="sto-3g",
            device="cpu",
            dispersion_memory_budget_bytes=1,
        ).singlepoint(cell)

    from generativeqc.periodic import OccupationMetadata

    occ = OccupationMetadata.fermi_dirac(smearing_width_eh=0.02)
    res = gqc.Calculator(
        "pbe-d3(bj)-rks",
        basis="sto-3g",
        device="cpu",
        energy_tolerance=1e-10,
        density_tolerance=1e-8,
    ).singlepoint(cell, occupations=occ)
    assert res.converged
    assert res.periodic is not None
    ec = res.periodic.energy_components
    assert ec is not None
    assert abs(ec["total"] - res.energy) < 1e-12
    assert abs((ec["internal"] + ec["entropy"]) - ec["free"]) < 1e-12


def test_periodic_ecp_large_reciprocal_equivalent_kpoint() -> None:
    """Verify periodic ECP phases reduce reciprocal-equivalent fractional k-points."""
    cell = _silicon_ecp_cell(a=12.0, distorted=False)
    lanl2dz = load_ecp_basis("lanl2dz")
    calc = gqc.Calculator(
        "pbe-rks",
        basis=lanl2dz,
        device="cpu",
        energy_tolerance=1e-10,
        density_tolerance=1e-8,
    )
    e_gamma = calc.singlepoint(
        cell, kpoints=KPointSampling.explicit(((0.0, 0.0, 0.0),), (1.0,))
    )
    e_shifted = calc.singlepoint(
        cell, kpoints=KPointSampling.explicit(((1e16, 0.0, 0.0),), (1.0,))
    )
    assert e_gamma.converged and e_shifted.converged
    assert abs(e_gamma.energy - e_shifted.energy) < 1e-10


# ---------------------------------------------------------------------------
# Real-GPU CUDA parity across ECP, dispersion, and compiler-imported XC/hybrids
# ---------------------------------------------------------------------------


def test_periodic_ecp_cuda_parity() -> None:
    """Verify real-GPU CUDA parity for periodic ECP (SiH4 with lanl2dz)."""
    if not _cuda_periodic_available():
        pytest.skip("CUDA periodic DFT backend not available")
    cell = _silicon_ecp_cell(a=12.0, distorted=True)
    kpts = KPointSampling.monkhorst_pack((2, 1, 1))
    lanl2dz = load_ecp_basis("lanl2dz")
    cpu = gqc.Calculator("pbe-rks", basis=lanl2dz, device="cpu").singlepoint(
        cell, kpoints=kpts, properties=("energy", "forces", "stress")
    )
    cuda = gqc.Calculator("pbe-rks", basis=lanl2dz, device="cuda").singlepoint(
        cell, kpoints=kpts, properties=("energy", "forces", "stress")
    )
    assert cpu.converged and cuda.converged
    assert abs(cpu.energy - cuda.energy) < 1e-8
    assert np.allclose(cpu.forces, cuda.forces, atol=1e-6)
    assert np.allclose(cpu.stress, cuda.stress, atol=1e-6)


@pytest.mark.parametrize(
    "method",
    ["pbe-d3(bj)-rks", "pbe-d4-rks", "blyp-rks", "scan-rks", "b3lyp-rks", "b3lyp-uks"],
)
def test_periodic_dispersion_and_general_xc_cuda_parity(method: str) -> None:
    """Verify real-GPU CUDA parity for periodic dispersion and general XC/hybrids."""
    if not _cuda_periodic_available():
        pytest.skip("CUDA periodic DFT backend not available")
    is_uks = method.endswith("-uks")
    cell = _he_h_doublet_cell(a=6.4) if is_uks else _h2_cell(a=6.2, distorted=True)
    kpts = KPointSampling.monkhorst_pack((2, 1, 1))
    cpu = gqc.Calculator(method, basis="sto-3g", device="cpu").singlepoint(
        cell, kpoints=kpts, properties=("energy", "forces", "stress")
    )
    cuda = gqc.Calculator(method, basis="sto-3g", device="cuda").singlepoint(
        cell, kpoints=kpts, properties=("energy", "forces", "stress")
    )
    assert cpu.converged and cuda.converged
    assert abs(cpu.energy - cuda.energy) < 1e-8
    assert np.allclose(cpu.forces, cuda.forces, atol=1e-6)
    assert np.allclose(cpu.stress, cuda.stress, atol=1e-6)


def test_periodic_lda_uks_state_string_ecp_and_d3_reference_oracle() -> None:
    """Verify libxc-uks:LDA state spin_polarized, string-named ECP core count, and periodic D3(BJ) lattice sum."""
    # 1. libxc-uks:LDA_X sets spin_polarized=True on converged PeriodicState.
    cell_doublet = _he_h_doublet_cell(a=6.4)
    calc_lda_uks = gqc.Calculator("libxc-uks:LDA_X", basis="sto-3g", device="cpu")
    with calc_lda_uks.converge_periodic_state(
        cell_doublet, kpoints=KPointSampling.gamma()
    ) as st:
        assert st.spin_polarized is True

    # 2. ECP basis resolves ecp_core_electrons during Python multiplicity validation.
    #    Si (Z=14) with lanl2dz has 10 ECP core electrons -> only 4 valence electrons, so
    #    multiplicity=7 (spin_excess=6 > 4) must be rejected with ValueError even though 6 <= 14.
    si_bad_mult = Cell(
        atoms=(gqc.Atom(14, (0.0, 0.0, 0.0)),),
        lattice=((10.0, 0.0, 0.0), (0.0, 10.0, 0.0), (0.0, 0.0, 10.0)),
        charge=0,
        multiplicity=7,
    )
    with pytest.raises(ValueError, match=r"multiplicity|electron count"):
        gqc.Calculator(
            "pbe-uks", basis=load_ecp_basis("lanl2dz"), device="cpu"
        ).singlepoint(si_bad_mult)

    # 3. Independent direct periodic lattice-sum D3(BJ) oracle on simple-cubic He (a=7.0 Bohr).
    #    At a=7.0 Bohr, CN(He) ~ 0, so Grimme D3(BJ) 2-body energy is exact closed-form over T != 0
    #    with published Grimme PBE parameters (s6=1.0, s8=0.7875, a1=0.4289, a2=4.4407)
    #    and Grimme DFT-D3 He reference constants (C6=1.5583, r4r2=1.56637132).
    a_he = 7.0
    he_cell = Cell(
        atoms=(gqc.Atom(2, (0.0, 0.0, 0.0)),),
        lattice=((a_he, 0.0, 0.0), (0.0, a_he, 0.0), (0.0, 0.0, a_he)),
    )
    e_pbe = (
        gqc.Calculator("pbe-rks", basis="sto-3g", device="cpu")
        .singlepoint(he_cell, properties=("energy",))
        .energy
    )
    e_d3 = (
        gqc.Calculator("pbe-d3(bj)-rks", basis="sto-3g", device="cpu")
        .singlepoint(he_cell, properties=("energy",))
        .energy
    )
    e_disp_native = e_d3 - e_pbe

    c6 = 1.5583
    r4r2 = 1.56637132
    c8 = 3.0 * c6 * r4r2 * r4r2
    r0_bj = (c8 / c6) ** 0.5
    f_bj = 0.4289 * r0_bj + 4.4407
    e_disp_ref = 0.0
    n_lim = int(60.0 // a_he) + 2
    for ix in range(-n_lim, n_lim + 1):
        for iy in range(-n_lim, n_lim + 1):
            for iz in range(-n_lim, n_lim + 1):
                if ix == 0 and iy == 0 and iz == 0:
                    continue
                r = a_he * float((ix * ix + iy * iy + iz * iz) ** 0.5)
                if r > 60.0:
                    continue
                e_disp_ref += -0.5 * (
                    1.0 * c6 / (r**6 + f_bj**6) + 0.7875 * c8 / (r**8 + f_bj**8)
                )
    assert abs(e_disp_native - e_disp_ref) < 1.0e-11
