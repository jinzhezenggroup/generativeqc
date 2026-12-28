"""Independent PySCF-oracle validation for generativeqc.wavefunction post-analysis."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from generativeqc import (
    Atom,
    Calculator,
    Primitive,
    Shell,
)
from generativeqc.wavefunction import (
    analyze_esp_surface,
    analyze_fukui,
    analyze_populations,
    compute_dos,
    evaluate_esp,
    evaluate_fukui_fields,
    evaluate_real_space_fields,
    write_field_cube,
    write_molden,
)

if TYPE_CHECKING:
    from pathlib import Path

WATER = [
    ("O", (0.0, 0.0, 0.0)),
    ("H", (0.0, -1.43233673, 1.10715266)),
    ("H", (0.0, 1.43233673, 1.10715266)),
]

METHANE = [
    ("C", (0.0, 0.0, 0.0)),
    ("H", (1.1886, 1.1886, 1.1886)),
    ("H", (-1.1886, -1.1886, 1.1886)),
    ("H", (-1.1886, 1.1886, -1.1886)),
    ("H", (1.1886, -1.1886, -1.1886)),
]


def _pyscf_basis_from_gqc(
    atoms: list[tuple[str, tuple[float, float, float]]], basis: str
) -> dict[str, Any]:
    """Share exact decimal basis inputs with PySCF without sharing normalization or integrals."""
    calculator = Calculator(basis=basis, device="cpu")
    parsed_atoms = tuple(map(Atom.from_value, atoms))
    shells = calculator._shells_for_atoms(parsed_atoms)
    seen: dict[str, int] = {}
    for idx, (sym, _) in enumerate(atoms):
        seen.setdefault(sym, idx)
    return {
        sym: [
            [
                shell.angular_momentum,
                *[[prim.exponent, prim.coefficient] for prim in shell.primitives],
            ]
            for shell in shells
            if shell.atom_index == first_idx
        ]
        for sym, first_idx in seen.items()
    }


def _pyscf_mol(
    atoms: list[tuple[str, tuple[float, float, float]]],
    basis: str,
    *,
    charge: int = 0,
    multiplicity: int = 1,
    cart: bool = False,
) -> Any:
    pyscf = pytest.importorskip("pyscf")
    return pyscf.gto.M(
        atom=atoms,
        unit="Bohr",
        basis=_pyscf_basis_from_gqc(atoms, basis),
        charge=charge,
        spin=multiplicity - 1,
        cart=cart,
        verbose=0,
    )


@pytest.mark.parametrize("method,charge,multiplicity", [("rhf", 0, 1), ("uhf", 1, 2)])
@pytest.mark.parametrize("basis", ["sto-3g", "def2-svp"])
def test_populations_bond_orders_and_valences_match_pyscf(
    method: str, charge: int, multiplicity: int, basis: str
) -> None:
    """Mulliken/Lowdin charges, spin populations, Mayer/Wiberg bond orders, and NOs."""
    mol = _pyscf_mol(WATER, basis, charge=charge, multiplicity=multiplicity)
    from pyscf import scf

    mf = scf.RHF(mol) if method == "rhf" else scf.UHF(mol)
    mf.conv_tol = 1e-12
    mf.kernel()
    assert mf.converged

    res = Calculator(
        method=method,
        basis=basis,
        basis_representation="spherical",
        energy_tolerance=1e-12,
        density_tolerance=1e-10,
    ).singlepoint(
        WATER,
        charge=charge,
        multiplicity=multiplicity,
        properties=("energy", "density"),
    )

    pop = analyze_populations(res.density)
    ovlp = mol.intor("int1e_ovlp")
    dm = mf.make_rdm1()
    if dm.ndim == 2:
        dm_a = dm_b = 0.5 * dm
    else:
        dm_a, dm_b = dm[0], dm[1]
    dm_spin = dm_a - dm_b

    # Independent Mulliken charges & spin populations.
    expected_mulliken = mf.mulliken_pop(verbose=0)[1]
    np.testing.assert_allclose(pop.mulliken_charges, expected_mulliken, atol=2e-6)
    assert pop.mulliken_charges.sum() == pytest.approx(charge, abs=1e-10)
    assert pop.lowdin_charges.sum() == pytest.approx(charge, abs=1e-10)
    assert pop.mulliken_spin_populations.sum() == pytest.approx(
        multiplicity - 1, abs=1e-9
    )
    assert pop.lowdin_spin_populations.sum() == pytest.approx(
        multiplicity - 1, abs=1e-9
    )

    # Independent Mayer & Wiberg bond orders.
    ps_a, ps_b = dm_a @ ovlp, dm_b @ ovlp
    mayer_pair = 2.0 * (ps_a * ps_a.T + ps_b * ps_b.T)
    eigvals, eigvecs = np.linalg.eigh(ovlp)
    s_half = (eigvecs * np.sqrt(eigvals)) @ eigvecs.T
    pl_a = s_half @ dm_a @ s_half
    pl_b = s_half @ dm_b @ s_half
    wiberg_pair = 2.0 * (pl_a**2 + pl_b**2)

    slices = mol.aoslice_by_atom()
    expected_mayer = np.zeros((3, 3))
    expected_wiberg = np.zeros((3, 3))
    for a, (_, _, a0, a1) in enumerate(slices):
        for b, (_, _, b0, b1) in enumerate(slices):
            if a != b:
                expected_mayer[a, b] = mayer_pair[a0:a1, b0:b1].sum()
                expected_wiberg[a, b] = wiberg_pair[a0:a1, b0:b1].sum()
    np.testing.assert_allclose(pop.mayer_bond_orders, expected_mayer, atol=2e-6)
    np.testing.assert_allclose(pop.wiberg_bond_orders, expected_wiberg, atol=2e-6)
    # O-H covalent single bond order should be ~0.85-1.05; non-bonded H-H near 0.
    assert 0.65 < pop.mayer_bond_orders[0, 1] < 1.15
    assert pop.mayer_bond_orders[1, 2] < 0.08
    # Closed-shell free valence vanishes identically; radical free valence is positive.
    if method == "rhf":
        np.testing.assert_allclose(pop.mayer_free_valence, 0.0, atol=1e-7)
    else:
        assert pop.mayer_free_valence.sum() > 0.5

    # Natural orbitals satisfy C^T S C = I and reproduce the density matrix P = C diag(n) C^T.
    c_no = pop.natural_orbitals
    np.testing.assert_allclose(
        c_no.T @ pop.overlap_matrix @ c_no, np.eye(mol.nao), atol=1e-11
    )
    p_rebuilt = (c_no * pop.natural_occupations[None, :]) @ c_no.T
    np.testing.assert_allclose(p_rebuilt, res.density.matrix, atol=1e-11)
    assert pop.natural_occupations.sum() == pytest.approx(mol.nelectron, abs=1e-10)
    # Spin population matches PySCF Mulliken spin density.
    expected_mulliken_spin = np.array(
        [
            np.einsum("ij,ji->", dm_spin[a0:a1, :], ovlp[:, a0:a1])
            for _, _, a0, a1 in slices
        ]
    )
    np.testing.assert_allclose(
        pop.mulliken_spin_populations, expected_mulliken_spin, atol=2e-6
    )


@pytest.mark.parametrize("method,charge,multiplicity", [("rhf", 0, 1), ("uhf", 1, 2)])
def test_real_space_fields_match_pyscf_eval_ao_deriv2(
    method: str, charge: int, multiplicity: int
) -> None:
    """Validate rho, grad, Laplacian, Hessian eigenvalues, RDG, sign(l2)*rho, tau, ELF, LOL."""
    mol = _pyscf_mol(WATER, "def2-svp", charge=charge, multiplicity=multiplicity)
    from pyscf import dft, scf

    mf = scf.RHF(mol) if method == "rhf" else scf.UHF(mol)
    mf.conv_tol = 1e-12
    mf.kernel()
    res = Calculator(
        method=method,
        basis="def2-svp",
        basis_representation="spherical",
        energy_tolerance=1e-12,
        density_tolerance=1e-10,
    ).singlepoint(
        WATER,
        charge=charge,
        multiplicity=multiplicity,
        properties=("energy", "density"),
    )

    points = np.array(
        [
            [0.2, 0.1, 0.4],
            [
                0.0,
                -0.7,
                0.55,
            ],  # near O-H bond midpoint (covalent: lambda_2 < 0, high ELF)
            [0.0, 0.0, 1.3],
            [-1.1, 0.9, -0.6],
            [2.0, -1.5, 1.2],
        ],
        dtype=np.float64,
    )
    fields = evaluate_real_space_fields(
        res.density,
        points,
        fields=(
            "density",
            "spin_density",
            "gradient",
            "gradient_norm",
            "laplacian",
            "hessian_eigenvalues",
            "rdg",
            "sign_lambda2_rho",
            "kinetic_energy_density",
            "elf",
            "lol",
            "esp",
        ),
        block_size=2,
    )

    ao = dft.numint.eval_ao(mol, points, deriv=2)  # (10, N, nao)
    dm = mf.make_rdm1()
    dm_a, dm_b = (0.5 * dm, 0.5 * dm) if dm.ndim == 2 else (dm[0], dm[1])
    dm_tot = dm_a + dm_b
    dm_spin = dm_a - dm_b

    phi = ao[0]
    gx, gy, gz = ao[1], ao[2], ao[3]
    rho_ref = np.einsum("pi,ij,pj->p", phi, dm_tot, phi)
    spin_ref = np.einsum("pi,ij,pj->p", phi, dm_spin, phi)
    grad_ref = np.stack(
        [
            2.0 * np.einsum("pi,ij,pj->p", phi, dm_tot, gx),
            2.0 * np.einsum("pi,ij,pj->p", phi, dm_tot, gy),
            2.0 * np.einsum("pi,ij,pj->p", phi, dm_tot, gz),
        ],
        axis=1,
    )
    gnorm_ref = np.linalg.norm(grad_ref, axis=1)
    # PySCF deriv=2 order: 4:xx, 5:xy, 6:xz, 7:yy, 8:yz, 9:zz
    hess_ref = np.empty((len(points), 3, 3))
    hxx = 2.0 * (
        np.einsum("pi,ij,pj->p", phi, dm_tot, ao[4])
        + np.einsum("pi,ij,pj->p", gx, dm_tot, gx)
    )
    hxy = 2.0 * (
        np.einsum("pi,ij,pj->p", phi, dm_tot, ao[5])
        + np.einsum("pi,ij,pj->p", gx, dm_tot, gy)
    )
    hxz = 2.0 * (
        np.einsum("pi,ij,pj->p", phi, dm_tot, ao[6])
        + np.einsum("pi,ij,pj->p", gx, dm_tot, gz)
    )
    hyy = 2.0 * (
        np.einsum("pi,ij,pj->p", phi, dm_tot, ao[7])
        + np.einsum("pi,ij,pj->p", gy, dm_tot, gy)
    )
    hyz = 2.0 * (
        np.einsum("pi,ij,pj->p", phi, dm_tot, ao[8])
        + np.einsum("pi,ij,pj->p", gy, dm_tot, gz)
    )
    hzz = 2.0 * (
        np.einsum("pi,ij,pj->p", phi, dm_tot, ao[9])
        + np.einsum("pi,ij,pj->p", gz, dm_tot, gz)
    )
    hess_ref[:, 0, 0] = hxx
    hess_ref[:, 0, 1] = hess_ref[:, 1, 0] = hxy
    hess_ref[:, 0, 2] = hess_ref[:, 2, 0] = hxz
    hess_ref[:, 1, 1] = hyy
    hess_ref[:, 1, 2] = hess_ref[:, 2, 1] = hyz
    hess_ref[:, 2, 2] = hzz
    eigs_ref = np.linalg.eigvalsh(hess_ref)
    lap_ref = hxx + hyy + hzz
    rdg_ref = gnorm_ref / (
        2.0 * ((3.0 * math.pi**2) ** (1.0 / 3.0)) * (rho_ref ** (4.0 / 3.0))
    )
    tau_ref = 0.5 * (
        np.einsum("pi,ij,pj->p", gx, dm_tot, gx)
        + np.einsum("pi,ij,pj->p", gy, dm_tot, gy)
        + np.einsum("pi,ij,pj->p", gz, dm_tot, gz)
    )

    np.testing.assert_allclose(fields.density, rho_ref, atol=3e-7, rtol=1e-6)
    np.testing.assert_allclose(fields.spin_density, spin_ref, atol=3e-7, rtol=1e-6)
    np.testing.assert_allclose(fields.gradient, grad_ref, atol=3e-6, rtol=1e-5)
    np.testing.assert_allclose(fields.gradient_norm, gnorm_ref, atol=3e-6, rtol=1e-5)
    np.testing.assert_allclose(fields.laplacian, lap_ref, atol=5e-6, rtol=1e-5)
    np.testing.assert_allclose(
        fields.hessian_eigenvalues, eigs_ref, atol=5e-6, rtol=1e-5
    )
    np.testing.assert_allclose(fields.rdg, rdg_ref, atol=5e-6, rtol=1e-5)
    np.testing.assert_allclose(
        fields.kinetic_energy_density, tau_ref, atol=3e-6, rtol=1e-5
    )
    assert np.all((fields.elf >= 0.0) & (fields.elf <= 1.0))
    assert np.all((fields.lol >= 0.0) & (fields.lol <= 1.0))
    # O-H covalent bond midpoint (index 1) has lambda_2 < 0 (attractive) and strong ELF > 0.75.
    assert fields.sign_lambda2_rho[1] < 0.0
    assert fields.elf[1] > 0.75

    # Exact analytic ESP oracle via PySCF libcint int1e_rinv.
    esp_ref = np.empty(len(points))
    atom_coords = mol.atom_coords()
    atom_charges = mol.atom_charges()
    for idx, pt in enumerate(points):
        with mol.with_rinv_origin(pt):
            v_el = np.einsum("ij,ji->", dm_tot, mol.intor("int1e_rinv"))
        v_nuc = np.sum(atom_charges / np.linalg.norm(atom_coords - pt, axis=1))
        esp_ref[idx] = v_nuc - v_el
    np.testing.assert_allclose(fields.esp, esp_ref, atol=3e-7, rtol=1e-6)


@pytest.mark.parametrize("representation", ["spherical", "cartesian"])
def test_analytic_esp_spdf_shells_match_libcint_machine_precision(
    representation: str,
) -> None:
    """Validate McMurchie-Davidson ESP for all s, p, d, f shells (spherical and Cartesian)."""
    gto = pytest.importorskip("pyscf.gto")
    atoms = [("He", (0.25, -0.35, 0.15)), ("He", (-0.45, 0.75, 0.85))]
    basis = [[angular, [0.85, 0.7], [0.22, -0.15]] for angular in range(4)]
    mol = gto.M(
        atom=atoms,
        unit="Bohr",
        basis={"He": basis},
        cart=representation == "cartesian",
        verbose=0,
    )
    shells = tuple(
        Shell(atom_i, angular, (Primitive(0.85, 0.7), Primitive(0.22, -0.15)))
        for atom_i in range(2)
        for angular in range(4)
    )
    rng = np.random.default_rng(2026)
    rand = rng.standard_normal((mol.nao, mol.nao))
    dm = 0.5 * (rand + rand.T)
    from generativeqc import ElectronicDensity

    density = ElectronicDensity(
        matrix=dm,
        spin_matrix=None,
        _atoms=tuple(map(Atom.from_value, atoms)),
        _shells=shells,
        _representation=representation,
        _charge=0,
        _multiplicity=1,
    )
    points = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.1, -0.8, 0.6],
            [-0.9, 1.4, -1.2],
            [5.5, -4.0, 3.2],  # exercises T >= 36 asymptotic Boys branch
        ],
        dtype=np.float64,
    )
    actual = evaluate_esp(density, points)

    norm = (
        np.sqrt(np.diag(mol.intor("int1e_ovlp")))
        if representation == "cartesian"
        else np.ones(mol.nao)
    )
    atom_coords = mol.atom_coords()
    atom_charges = mol.atom_charges()
    expected = np.empty(len(points))
    for idx, pt in enumerate(points):
        with mol.with_rinv_origin(pt):
            rinv = mol.intor("int1e_rinv") / np.outer(norm, norm)
        v_el = np.einsum("ij,ji->", dm, rinv)
        v_nuc = np.sum(atom_charges / np.linalg.norm(atom_coords - pt, axis=1))
        expected[idx] = v_nuc - v_el

    np.testing.assert_allclose(actual, expected, atol=1e-11, rtol=1e-11)


def test_esp_surface_polar_vs_nonpolar_descriptors() -> None:
    """Water (polar) must exhibit much higher MPI and broader ESP range than methane (nonpolar)."""
    water_res = Calculator(method="rhf", basis="sto-3g").singlepoint(
        WATER, properties=("energy", "density")
    )
    methane_res = Calculator(method="rhf", basis="sto-3g").singlepoint(
        METHANE, properties=("energy", "density")
    )
    surf_h2o = analyze_esp_surface(water_res.density, isovalue=0.001, spacing=0.4)
    surf_ch4 = analyze_esp_surface(methane_res.density, isovalue=0.001, spacing=0.45)

    assert surf_h2o.surface_area_bohr2 > 50.0
    assert surf_h2o.positive_area_bohr2 > 0.0 and surf_h2o.negative_area_bohr2 > 0.0
    assert surf_h2o.esp_min < -0.02 and surf_h2o.esp_max > 0.02
    assert 0.0 < surf_h2o.balance_parameter <= 0.25
    assert surf_h2o.molecular_polarity_index > 3.0 * surf_ch4.molecular_polarity_index
    assert surf_h2o.molecular_polarity_index_kcal_mol > 10.0
    # Verify extracted surface vertices actually lie near rho = 0.001 e/Bohr^3.
    vertex_rho = water_res.density.evaluate(surf_h2o.vertices)
    assert np.median(np.abs(vertex_rho - 0.001)) < 2e-4


@pytest.mark.parametrize(
    ("method", "expected"),
    [
        ("mulliken", (13 / 41, 28 / 41)),
        ("lowdin", (16 / 41, 25 / 41)),
        ("scpa", (1 / 5, 4 / 5)),
    ],
)
def test_dos_preserves_complex_orbital_and_ao_phases(
    method: str, expected: tuple[float, float]
) -> None:
    # In the real AO basis S^(1/2) = [[1, 1/2], [1/2, 1]]. Acting on
    # (1, 2) gives (2, 5/2), while S gives (13/4, 7/2).
    overlap = np.array([[1.25, 1.0], [1.0, 1.25]])
    coeff = np.array([[1.0], [2.0]]) / math.sqrt(41 / 4)
    for phases in (np.eye(2), np.diag([1.0, 1j])):
        for phase in (1.0, 1j):
            result = compute_dos(
                [0.0],
                phase * phases.conj().T @ coeff,
                phases.conj().T @ overlap @ phases,
                [0, 1],
                method=method,
                n_points=31,
            )
            np.testing.assert_allclose(
                result.orbital_composition[0], expected, atol=1e-13
            )
            np.testing.assert_allclose(result.pdos.sum(axis=0), result.tdos, atol=1e-13)
            assert np.isrealobj(result.pdos)


@pytest.mark.parametrize("method", ["mulliken", "lowdin", "scpa"])
def test_dos_rejects_zero_orbital(method: str) -> None:
    with pytest.raises(ValueError, match="orbital"):
        compute_dos([0.0], np.zeros((2, 1)), np.eye(2), [0, 1], method=method)


def test_dos_orbital_composition_and_sum_rules() -> None:
    """TDOS integrates to N_MO, PDOS sums to TDOS, and orbital rows sum to 1."""
    mol = _pyscf_mol(WATER, "sto-3g")
    from pyscf import scf

    mf = scf.RHF(mol)
    mf.conv_tol = 1e-12
    mf.kernel()
    ovlp = mol.intor("int1e_ovlp")
    ao_atoms = np.repeat(
        np.arange(mol.natm),
        [a1 - a0 for _, _, a0, a1 in mol.aoslice_by_atom()],
    )
    for method in ("mulliken", "lowdin", "scpa"):
        for broadening in ("gaussian", "lorentzian"):
            dos = compute_dos(
                mf.mo_energy,
                mf.mo_coeff,
                ovlp,
                ao_atoms,
                fwhm=0.1,
                broadening=broadening,
                method=method,
                n_points=800,
            )
            np.testing.assert_allclose(
                dos.orbital_composition.sum(axis=1), 1.0, atol=1e-12
            )
            np.testing.assert_allclose(dos.pdos.sum(axis=0), dos.tdos, atol=1e-12)
            if broadening == "gaussian":
                integral = float(np.trapezoid(dos.tdos, dos.energy_grid))
                assert integral == pytest.approx(mol.nao, rel=5e-3)


def test_fukui_indices_and_real_space_fields_sum_rules() -> None:
    """Condensed Fukui indices sum to 1 (f+, f-, f0) and 0 (dual descriptor)."""
    calc_n = Calculator(method="rhf", basis="sto-3g")
    calc_u = Calculator(method="uhf", basis="sto-3g")
    d_neutral = calc_n.singlepoint(
        WATER, charge=0, multiplicity=1, properties=("energy", "density")
    ).density
    d_cation = calc_u.singlepoint(
        WATER, charge=1, multiplicity=2, properties=("energy", "density")
    ).density
    d_anion = calc_u.singlepoint(
        WATER, charge=-1, multiplicity=2, properties=("energy", "density")
    ).density

    for cation, anion in (
        (d_anion, d_cation),
        (d_neutral, d_anion),
        (d_cation, d_neutral),
    ):
        with pytest.raises(ValueError, match="charge"):
            analyze_fukui(d_neutral, cation, anion)
        with pytest.raises(ValueError, match="charge"):
            evaluate_fukui_fields(d_neutral, cation, anion, [[0.0, 0.0, 0.5]])

    # A charged reference has the same one-electron sum rules.
    d_dication = calc_n.singlepoint(
        WATER, charge=2, multiplicity=1, properties=("energy", "density")
    ).density
    charged = analyze_fukui(d_cation, d_dication, d_neutral)
    assert charged.f_plus.sum() == pytest.approx(1.0, abs=1e-10)
    assert charged.f_minus.sum() == pytest.approx(1.0, abs=1e-10)

    fukui = analyze_fukui(d_neutral, d_cation, d_anion, method="lowdin")
    assert fukui.f_plus.sum() == pytest.approx(1.0, abs=1e-10)
    assert fukui.f_minus.sum() == pytest.approx(1.0, abs=1e-10)
    assert fukui.f_zero.sum() == pytest.approx(1.0, abs=1e-10)
    assert fukui.dual_descriptor.sum() == pytest.approx(0.0, abs=1e-10)
    # In water, HOMO is oxygen lone pair => oxygen has largest electrophilic attack index f-.
    assert fukui.f_minus[0] > fukui.f_minus[1]

    pts = np.array([[0.0, 0.0, 0.5], [0.0, -1.0, 0.8]])
    rf = evaluate_fukui_fields(d_neutral, d_cation, d_anion, pts)
    np.testing.assert_allclose(
        rf["dual_descriptor"], rf["f_plus"] - rf["f_minus"], atol=1e-14
    )
    np.testing.assert_allclose(
        rf["f_zero"], 0.5 * (rf["f_plus"] + rf["f_minus"]), atol=1e-14
    )


@pytest.mark.parametrize("representation", ["spherical", "cartesian"])
def test_molden_export_roundtrips_through_pyscf_loader(
    tmp_path: Path, representation: str
) -> None:
    """Exported .molden must parse cleanly in PySCF and preserve electron count and density."""
    molden = pytest.importorskip("pyscf.tools.molden")
    res = Calculator(
        method="rhf",
        basis="def2-svp",
        basis_representation=representation,
        energy_tolerance=1e-12,
        density_tolerance=1e-10,
    ).singlepoint(WATER, properties=("energy", "density"))

    out_path = tmp_path / f"water_{representation}.molden"
    write_molden(out_path, res.density)
    mol_loaded, _ene, mo_coeff, mo_occ, _irrep, _spins = molden.load(str(out_path))
    assert mol_loaded.natm == 3
    assert mo_occ.sum() == pytest.approx(10.0, abs=1e-8)

    # Verify the loaded Molden wavefunction reproduces electron density at arbitrary points!
    pts = np.array([[0.15, 0.25, 0.35], [0.0, -0.7, 0.55], [1.2, -0.3, 0.8]])
    dm_loaded = (mo_coeff * mo_occ[None, :]) @ mo_coeff.T
    gto_tag = "GTOval_sph" if representation == "spherical" else "GTOval_cart"
    ao_loaded = mol_loaded.eval_gto(gto_tag, pts)
    rho_loaded = np.einsum("pi,ij,pj->p", ao_loaded, dm_loaded, ao_loaded)
    rho_expected = res.density.evaluate(pts)
    np.testing.assert_allclose(rho_loaded, rho_expected, atol=2e-6, rtol=1e-5)


def test_molden_rejects_invalid_orbitals_before_replacing_file(tmp_path: Path) -> None:
    density = (
        Calculator(method="rhf", basis="sto-3g", device="cpu")
        .singlepoint(
            [("H", (0.0, 0.0, -0.7)), ("H", (0.0, 0.0, 0.7))],
            properties=("energy", "density"),
        )
        .density
    )
    coeff = analyze_populations(density).natural_orbitals
    path = tmp_path / "h2.molden"
    write_molden(path, density)
    original = path.read_bytes()

    for name, invalid in (
        ("orbital_occupations", [2.0]),
        ("orbital_occupations", [2.0, 0.0, 0.0]),
        ("orbital_energies", [[-0.5, 0.5]]),
        ("orbital_energies", [np.nan, 0.5]),
        ("orbital_occupations", [2.0, np.inf]),
        ("orbital_coefficients", 1j * coeff),
        ("orbital_coefficients", np.full_like(coeff, np.nan)),
        ("orbital_coefficients", coeff[:, :0]),
    ):
        with pytest.raises(ValueError, match=name):
            write_molden(path, density, **{name: invalid})
        assert path.read_bytes() == original

    # A valid subset uses its own MO count, independent of the AO dimension.
    write_molden(
        path,
        density,
        orbital_coefficients=coeff[:, :1],
        orbital_occupations=[2.0],
        orbital_energies=[-0.5],
    )
    assert path.read_text(encoding="ascii").count(" Occup=") == 1


def test_gto_radial_norm_matches_pyscf_and_molden_raw_contractions(
    tmp_path: Path,
) -> None:
    """Verify _gto_radial_norm matches PySCF gto_norm and Molden [GTO] keeps unit radial norm."""
    gto = pytest.importorskip("pyscf.gto")
    from generativeqc.wavefunction import _double_factorial, _gto_radial_norm

    for ang in (0, 1, 2, 3):
        for alpha in (0.15, 1.3, 12.7):
            assert _gto_radial_norm(ang, alpha) == pytest.approx(
                float(gto.gto_norm(ang, alpha)), rel=1e-13, abs=1e-15
            )

    res = Calculator(
        method="rhf",
        basis="def2-svp",
        basis_representation="spherical",
        energy_tolerance=1e-12,
        density_tolerance=1e-10,
    ).singlepoint(WATER, properties=("energy", "density"))
    out_path = tmp_path / "water_norm.molden"
    write_molden(out_path, res.density)

    # Parse raw [GTO] primitives without PySCF renormalization and confirm every
    # exported contracted shell has unit radial norm (not inflated by 2^((l+1)/2)).
    letter_to_l = {"s": 0, "p": 1, "d": 2, "f": 3}
    lines = out_path.read_text(encoding="ascii").splitlines()
    idx = lines.index("[GTO]") + 1
    checked_shells = 0
    while idx < len(lines) and not lines[idx].startswith("["):
        header = lines[idx].split()
        idx += 1
        if not header:
            continue
        if len(header) == 2 and header[1] == "0":
            continue
        if header[0] in letter_to_l:
            ang = letter_to_l[header[0]]
            nprim = int(header[1])
            exps = []
            coeffs = []
            for _ in range(nprim):
                e_str, c_str = lines[idx].split()
                exps.append(float(e_str))
                coeffs.append(float(c_str))
                idx += 1
            exps_arr = np.array(exps, dtype=np.float64)
            rad_c = np.array(
                [
                    c * float(gto.gto_norm(ang, a))
                    for a, c in zip(exps, coeffs, strict=True)
                ],
                dtype=np.float64,
            )
            alpha_sum = exps_arr[:, None] + exps_arr[None, :]
            rad_ovlp = (
                math.sqrt(math.pi)
                * _double_factorial(2 * ang + 1)
                / ((2.0 ** (ang + 2)) * (alpha_sum ** (ang + 1.5)))
            )
            assert math.sqrt(float(rad_c @ rad_ovlp @ rad_c)) == pytest.approx(
                1.0, abs=1e-8
            )
            if nprim == 1:
                assert abs(coeffs[0]) == pytest.approx(1.0, abs=1e-8)
            checked_shells += 1
    assert checked_shells == len(res.density._shells)


def test_molden_export_preserves_density_with_interleaved_atom_shells(
    tmp_path: Path,
) -> None:
    """Interleaved shell ordering across atoms must not scramble exported [MO] coefficients."""
    molden = pytest.importorskip("pyscf.tools.molden")

    base_res = Calculator(
        method="rhf",
        basis="sto-3g",
        basis_representation="spherical",
    ).singlepoint(WATER, properties=("energy", "density"))
    grouped_shells = list(base_res.density._shells)
    # Interleave shells across atoms so atom_index is non-monotonic: [atom 0, atom 1, atom 2, atom 0, ...]
    by_atom: dict[int, list] = {}
    for sh in grouped_shells:
        by_atom.setdefault(sh.atom_index, []).append(sh)
    interleaved = []
    max_len = max(len(v) for v in by_atom.values())
    for k in range(max_len):
        for atom_idx in sorted(by_atom):
            if k < len(by_atom[atom_idx]):
                interleaved.append(by_atom[atom_idx][k])
    assert [sh.atom_index for sh in interleaved] != [
        sh.atom_index for sh in grouped_shells
    ]

    interleaved_res = Calculator(
        method="rhf",
        basis=interleaved,
        basis_representation="spherical",
        energy_tolerance=1e-12,
        density_tolerance=1e-10,
    ).singlepoint(WATER, properties=("energy", "density"))
    out_path = tmp_path / "water_interleaved.molden"
    write_molden(out_path, interleaved_res.density)
    mol_loaded, _ene, mo_coeff, mo_occ, _irrep, _spins = molden.load(str(out_path))
    pts = np.array([[0.15, 0.25, 0.35], [0.0, -0.7, 0.55], [1.2, -0.3, 0.8]])
    dm_loaded = (mo_coeff * mo_occ[None, :]) @ mo_coeff.T
    ao_loaded = mol_loaded.eval_gto("GTOval_sph", pts)
    rho_loaded = np.einsum("pi,ij,pj->p", ao_loaded, dm_loaded, ao_loaded)
    rho_expected = interleaved_res.density.evaluate(pts)
    np.testing.assert_allclose(rho_loaded, rho_expected, atol=2e-6, rtol=1e-5)


def test_write_field_cube_exports_esp_and_elf(tmp_path: Path) -> None:
    """write_field_cube exports valid Gaussian Cube files matching evaluate_real_space_fields."""
    res = Calculator(method="rhf", basis="sto-3g").singlepoint(
        WATER, properties=("energy", "density")
    )
    indices = np.column_stack(np.unravel_index(np.arange(8), (2, 2, 2)))
    pts = np.array([-0.5, -0.5, -0.5]) + indices * 0.5
    for field in ("elf", "esp"):
        cube_path = tmp_path / f"water_{field}.cube"
        write_field_cube(
            cube_path,
            res.density,
            field,
            origin=(-0.5, -0.5, -0.5),
            shape=(2, 2, 2),
            spacing=0.5,
            block_size=3,
        )
        lines = cube_path.read_text(encoding="ascii").splitlines()
        assert field in lines[0]
        values = np.fromstring(" ".join(lines[6 + len(WATER) :]), sep=" ")
        expected = getattr(
            evaluate_real_space_fields(res.density, pts, fields=(field,)), field
        )
        np.testing.assert_allclose(values, expected, rtol=1e-8, atol=1e-10)


def test_wavefunction_analysis_input_validation_and_edge_cases(tmp_path: Path) -> None:
    """Validate error handling, empty point inputs, and read-only output immutability."""
    res = Calculator(method="rhf", basis="sto-3g").singlepoint(
        WATER, properties=("energy", "density")
    )
    empty = evaluate_real_space_fields(
        res.density, np.empty((0, 3)), fields=("density", "esp", "elf")
    )
    assert empty.density.shape == (0,)
    assert empty.esp.shape == (0,)
    assert empty.elf.shape == (0,)

    pop = analyze_populations(res.density)
    assert not pop.mayer_bond_orders.flags.writeable
    assert not pop.natural_orbitals.flags.writeable

    with pytest.raises(ValueError, match="unsupported real-space fields"):
        evaluate_real_space_fields(
            res.density, np.zeros((1, 3)), fields=("not_a_field",)
        )
    with pytest.raises(ValueError, match="scalar real-space field"):
        write_field_cube(
            tmp_path / "bad.cube",
            res.density,
            "gradient",
            origin=(0, 0, 0),
            shape=(2, 2, 2),
        )
    shifted = [("O", (0.1, 0.0, 0.0)), WATER[1], WATER[2]]
    shifted_density = (
        Calculator(method="rhf", basis="sto-3g")
        .singlepoint(shifted, properties=("energy", "density"))
        .density
    )
    with pytest.raises(ValueError, match="fixed geometry"):
        analyze_fukui(res.density, shifted_density, res.density)


def test_molden_gto_radial_norm_and_interleaved_shells(tmp_path: Path) -> None:
    """Molden [GTO] single-primitive coefficients must equal 1.0 and [MO] must follow atom-grouped [GTO] order."""
    gto = pytest.importorskip("pyscf.gto")
    molden = pytest.importorskip("pyscf.tools.molden")
    from generativeqc import Primitive, Shell
    from generativeqc.wavefunction import _gto_radial_norm

    for angular in range(4):
        for alpha in (0.37, 1.85):
            assert _gto_radial_norm(angular, alpha) == pytest.approx(
                float(gto.gto_norm(angular, alpha)), rel=1e-13, abs=1e-14
            )

    res = Calculator(
        method="rhf",
        basis="def2-svp",
        basis_representation="spherical",
        energy_tolerance=1e-12,
        density_tolerance=1e-10,
    ).singlepoint(WATER, properties=("energy", "density"))
    out_path = tmp_path / "water_norm.molden"
    write_molden(out_path, res.density)
    lines = out_path.read_text(encoding="ascii").splitlines()
    gto_start = lines.index("[GTO]") + 1
    gto_end = next(i for i in range(gto_start, len(lines)) if lines[i].startswith("["))
    single_prim_coeffs: list[float] = []
    idx = gto_start
    while idx < gto_end:
        tokens = lines[idx].split()
        if len(tokens) == 3 and tokens[0] in ("s", "p", "d", "f"):
            nprim = int(tokens[1])
            if nprim == 1:
                single_prim_coeffs.append(float(lines[idx + 1].split()[1]))
            idx += 1 + nprim
        else:
            idx += 1
    assert single_prim_coeffs
    np.testing.assert_allclose(single_prim_coeffs, 1.0, rtol=1e-8, atol=1e-8)

    # Non-atom-grouped custom Shell list (atom 0, atom 1, atom 0) must align [MO] with [GTO].
    h2 = [("H", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 1.4))]
    interleaved = (
        Shell(0, 0, (Primitive(0.5, 1.0),)),
        Shell(1, 0, (Primitive(1.5, 1.0),)),
        Shell(0, 0, (Primitive(3.0, 1.0),)),
    )
    res_h2 = Calculator(
        method="rhf",
        basis=interleaved,
        energy_tolerance=1e-12,
        density_tolerance=1e-10,
    ).singlepoint(h2, properties=("energy", "density"))
    h2_molden = tmp_path / "h2_interleaved.molden"
    write_molden(h2_molden, res_h2.density)
    mol_loaded, _ene, mo_coeff, mo_occ, _irrep, _spins = molden.load(str(h2_molden))
    pts = np.array([[0.1, 0.2, 0.3], [0.0, 0.0, 1.1], [0.4, -0.2, 1.6]])
    dm_loaded = (mo_coeff * mo_occ[None, :]) @ mo_coeff.T
    ao_loaded = mol_loaded.eval_gto("GTOval_sph", pts)
    rho_loaded = np.einsum("pi,ij,pj->p", ao_loaded, dm_loaded, ao_loaded)
    np.testing.assert_allclose(
        rho_loaded, res_h2.density.evaluate(pts), atol=1e-6, rtol=1e-5
    )
