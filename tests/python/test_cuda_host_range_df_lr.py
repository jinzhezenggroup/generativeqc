"""Verify CUDA host-range DF long-range exchange selection and explicit-selector validation."""

from __future__ import annotations

import os

import pytest
from generativeqc import Calculator, GridSpec, KsOptions


def test_unsupported_explicit_df_range_exchange_rejects_cleanly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unsupported RSH paths must reject GENERATIVEQC_DF_RANGE_EXCHANGE=df and invalid values."""
    atoms = [("H", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 1.4))]
    grid = KsOptions(grid=GridSpec.treutler(1))

    # CPU host-range UKS with DF does not support DF LR; explicit df must raise
    # NotImplementedError rather than silently running exact LR exchange.
    monkeypatch.setenv("GENERATIVEQC_DF_RANGE_EXCHANGE", "df")
    cpu_df = Calculator(
        method="wb97x-uks",
        basis="sto-3g",
        auxiliary_basis="sto-3g",
        device="cpu",
        density_fitting="cpu",
        precision="fp64",
        ks_options=grid,
    )
    with pytest.raises(NotImplementedError, match="GENERATIVEQC_DF_RANGE_EXCHANGE=df"):
        cpu_df.singlepoint(atoms, charge=1, multiplicity=2, properties=("energy",))

    # Explicit df without density fitting must fail with INVALID_ARGUMENT.
    cpu_exact = Calculator(
        method="wb97x-uks",
        basis="sto-3g",
        device="cpu",
        density_fitting="none",
        precision="fp64",
        ks_options=grid,
    )
    with pytest.raises(RuntimeError, match="requires density fitting"):
        cpu_exact.singlepoint(atoms, charge=1, multiplicity=2, properties=("energy",))

    # Invalid selector values must fail closed even on non-CUDA RSH paths.
    monkeypatch.setenv("GENERATIVEQC_DF_RANGE_EXCHANGE", "invalid")
    with pytest.raises(RuntimeError, match="auto, df or direct"):
        cpu_df.singlepoint(atoms, charge=1, multiplicity=2, properties=("energy",))

    # Default / direct on CPU host-range DF continues to run exact LR exchange.
    monkeypatch.delenv("GENERATIVEQC_DF_RANGE_EXCHANGE", raising=False)
    res = cpu_df.singlepoint(atoms, charge=1, multiplicity=2, properties=("energy",))
    assert res.converged
    assert res.ks_diagnostic.range_exchange_route == "exact"


def test_cuda_wb97x_uks_complete_ri_jk_and_selector_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CUDA wb97x-uks with DF admits complete RI-J/K by default and honors the LR selector."""
    if os.environ.get("GENERATIVEQC_DFT_CUDA_TEST") != "1":
        pytest.skip("requires an explicitly scheduled CUDA device")
    assert os.environ.get("SLURM_JOB_ID") or os.environ.get("LSB_JOBID")
    pytest.importorskip("pyscf")
    from generativeqc import Primitive, Shell
    from pyscf import df as pyscf_df
    from pyscf import dft as pyscf_dft
    from pyscf import gto

    mol = gto.M(
        atom="""
        O   0.00  0.00  0.00
        H   0.00  0.76  0.59
        H   0.00 -0.76  0.59
        """,
        unit="Angstrom",
        basis="def2-svp",
        charge=1,
        spin=1,
        verbose=0,
    )
    auxmol = pyscf_df.addons.make_auxmol(mol, "def2-svp-jkfit")

    def to_shells(m: gto.Mole) -> tuple[Shell, ...]:
        out = []
        for i in range(m.nbas):
            for column in m.bas_ctr_coeff(i).T:
                pairs = zip(m.bas_exp(i), column, strict=True)
                ps = tuple(Primitive(float(e), float(c)) for e, c in pairs if c != 0)
                out.append(Shell(int(m.bas_atom(i)), int(m.bas_angular(i)), ps))
        return tuple(out)

    atoms = list(
        zip(mol.atom_charges().tolist(), mol.atom_coords().tolist(), strict=True)
    )
    calc = Calculator(
        method="wb97x-uks",
        device="cuda",
        precision="fp64",
        basis=to_shells(mol),
        basis_representation="spherical",
        density_fitting="cuda",
        auxiliary_basis=to_shells(auxmol),
        ks_options=KsOptions(grid=GridSpec.treutler(3)),
        energy_tolerance=1e-11,
        density_tolerance=1e-9,
        screening_tolerance=1e-14,
        max_iterations=150,
    )

    # Default (unset) and explicit df both execute complete RI-J/K on CUDA.
    monkeypatch.delenv("GENERATIVEQC_DF_RANGE_EXCHANGE", raising=False)
    auto_res = calc.singlepoint(
        atoms, charge=1, multiplicity=2, properties=("energy", "density")
    )
    assert auto_res.converged and auto_res.executed_backend == "cuda"
    assert auto_res.ks_diagnostic.range_exchange_route == "fitted"
    auto_sel = auto_res.ks_diagnostic.to_payload()["execution_selection"]
    assert auto_sel["exact_erf_actions"] == 0

    monkeypatch.setenv("GENERATIVEQC_DF_RANGE_EXCHANGE", "df")
    df_res = calc.singlepoint(
        atoms, charge=1, multiplicity=2, properties=("energy", "density")
    )
    assert df_res.converged and df_res.executed_backend == "cuda"
    assert df_res.ks_diagnostic.range_exchange_route == "fitted"
    assert df_res.energy == pytest.approx(auto_res.energy, abs=1e-10, rel=0)

    # Explicit direct selects mixed full-range DF J/K + exact Direct LR K.
    monkeypatch.setenv("GENERATIVEQC_DF_RANGE_EXCHANGE", "direct")
    direct_res = calc.singlepoint(
        atoms, charge=1, multiplicity=2, properties=("energy", "density")
    )
    assert direct_res.converged and direct_res.executed_backend == "cuda"
    assert direct_res.ks_diagnostic.range_exchange_route == "exact"
    direct_sel = direct_res.ks_diagnostic.to_payload()["execution_selection"]
    assert direct_sel["exact_erf_actions"] > 0

    # Independent PySCF DF-UKS wB97X reference oracle (matching Treutler level 3).
    mf = pyscf_dft.UKS(mol).density_fit(auxbasis="def2-svp-jkfit")
    mf.xc = "HYB_GGA_XC_WB97X"
    mf.grids.level = 3
    mf.conv_tol = 1e-12
    mf.direct_scf_tol = 1e-14
    ref_energy = float(mf.kernel())
    assert mf.converged
    assert df_res.energy == pytest.approx(ref_energy, abs=5e-7, rel=0)
