"""Executable tests for expanded BSE orbital/aux basis pack and bundled ECP bases."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from generativeqc import Calculator, _basis_builtin, _native
from generativeqc.ecp import bundled_ecp_basis_names, load_ecp_basis

from tools.basis_pack_provenance import original_basis_pack_sha256

ROOT = Path(__file__).resolve().parents[2]
WATER = [
    ("O", (0.0, 0.0, 0.0)),
    ("H", (0.0, 1.43042809, 1.10715266)),
    ("H", (0.0, -1.43042809, 1.10715266)),
]


def test_expanded_pack_preserves_frozen_three_basis_provenance() -> None:
    assert (
        original_basis_pack_sha256(ROOT / "data/basis_pack.json")
        == "1bbb5611e5580d033e56eea7e24cf17ef85e58d0d6d67aa25e3732690822d6fe"
    )
    pack = json.loads((ROOT / "data/basis_pack.json").read_text(encoding="utf-8"))
    assert len(pack["bases"]) == 30
    for expected in (
        "def2-svpd",
        "def2-tzvpp",
        "def2-tzvpd",
        "pcseg-1",
        "cc-pvdz-f12",
        "def2-universal-jfit",
        "def2-universal-jkfit",
        "def2-svp-rifit",
        "def2-tzvp-rifit",
        "def2-tzvpp-rifit",
        "cc-pvdz-rifit",
        "cc-pvtz-rifit",
        "cc-pvdz-f12-optri",
    ):
        assert expected in pack["bases"]


def test_native_catalog_resolves_new_aux_bases_and_slash_aliases() -> None:
    library = _native.load_library(device="cpu")
    for alias, expected_name in (
        ("def2/j", "def2-universal-jfit"),
        ("def2/jk", "def2-universal-jkfit"),
        ("def2-svp/c", "def2-svp-rifit"),
        ("def2-tzvp/c", "def2-tzvp-rifit"),
        ("def2-tzvpp/c", "def2-tzvpp-rifit"),
        ("6-31g(d)", "6-31g*"),
        ("6-311g(d,p)", "6-311g**"),
    ):
        record = _basis_builtin.resolve_record(library, alias, "spherical")
        assert record.name == expected_name
        assert record.representation == "spherical"


def test_builtin_df_rhf_with_def2_tzvpp_and_def2_jk_matches_pyscf() -> None:
    pyscf = pytest.importorskip("pyscf")
    from pyscf import df as pyscf_df
    from pyscf import scf

    mol = pyscf.gto.M(
        atom=[(s, pos) for s, pos in WATER],
        unit="Bohr",
        basis="def2-tzvpp",
        verbose=0,
    )
    mf = pyscf_df.density_fit(scf.RHF(mol), auxbasis="def2-universal-jkfit")
    mf.conv_tol = 1e-12
    ref_energy = mf.kernel()

    calc = Calculator(
        method="rhf",
        basis="def2-tzvpp",
        auxiliary_basis="def2/jk",
        density_fitting="auto",
        basis_representation="spherical",
        device="cpu",
        energy_tolerance=1e-11,
    )
    res = calc.singlepoint(WATER, properties=("energy",))
    assert res.converged
    assert res.energy == pytest.approx(ref_energy, abs=1e-8)


def test_builtin_df_mp2_with_def2_svp_and_rifit_matches_pyscf() -> None:
    pyscf = pytest.importorskip("pyscf")
    from pyscf import df as pyscf_df
    from pyscf import scf
    from pyscf.mp import dfmp2

    mol = pyscf.gto.M(
        atom=[(s, pos) for s, pos in WATER],
        unit="Bohr",
        basis="def2-svp",
        verbose=0,
    )
    mf = pyscf_df.density_fit(scf.RHF(mol), auxbasis="def2-universal-jkfit")
    mf.conv_tol = 1e-12
    mf.kernel()
    mp2 = dfmp2.DFMP2(mf)
    mp2.with_df = pyscf_df.DF(mol, auxbasis="def2-svp-ri")
    mp2.kernel()
    ref_energy = float(mf.e_tot + mp2.e_corr)

    calc = Calculator(
        method="mp2",
        basis="def2-svp",
        auxiliary_basis="def2/jk",
        correlation_auxiliary_basis="def2-svp/c",
        density_fitting="auto",
        basis_representation="spherical",
        device="cpu",
        energy_tolerance=1e-11,
    )
    res = calc.singlepoint(WATER, properties=("energy",))
    assert res.converged
    assert res.energy == pytest.approx(ref_energy, abs=1e-7)


def test_bundled_bse_ecp_pack_executes_heavy_element_hi_matching_pyscf() -> None:
    pyscf = pytest.importorskip("pyscf")
    from pyscf import scf

    assert set(bundled_ecp_basis_names()) >= {"def2-svp", "def2-tzvp", "lanl2dz"}
    ecp_basis = load_ecp_basis("def2-svp")
    assert ecp_basis.representation == "spherical"
    hi_atoms = [("H", (0.0, 0.0, 0.0)), ("I", (0.0, 0.0, 3.04))]

    mol = pyscf.gto.M(
        atom=[(s, pos) for s, pos in hi_atoms],
        unit="Bohr",
        basis="def2-svp",
        ecp="def2-svp",
        verbose=0,
    )
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-12
    ref_energy = mf.kernel()

    calc = Calculator(
        method="rhf",
        basis=ecp_basis,
        basis_representation="spherical",
        device="cpu",
        energy_tolerance=1e-11,
    )
    res = calc.singlepoint(hi_atoms, properties=("energy",))
    assert res.converged
    assert res.energy == pytest.approx(ref_energy, abs=1e-7)
