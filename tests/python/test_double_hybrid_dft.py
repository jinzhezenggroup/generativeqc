"""Tests for double-hybrid DFT MethodIR, composite D3(BJ) specs, and PySCF parity."""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest
from generativeqc import (
    Atom,
    Calculator,
    method_capabilities,
)
from generativeqc.dispersion import evaluate_d3_correction, evaluate_d4_correction
from generativeqc.double_hybrid import (
    DoubleHybridResult,
    available_double_hybrids,
    evaluate_double_hybrid,
)
from generativeqc_compiler.method import (
    METHOD_CATALOG,
    MethodIR,
    MethodSpec,
    PT2CorrelationPrimitive,
    PT2CorrelationSpec,
    compile_ks_execution_plan,
    d3_bj_spec_for_method,
    resolve_method,
)

H2O_BOHR = [
    ("O", (0.0, 0.0, 0.0)),
    ("H", (0.0, 1.43042809, 1.10715266)),
    ("H", (0.0, -1.43042809, 1.10715266)),
]

NH2_BOHR = [
    ("N", (0.0, 0.0, 0.0)),
    ("H", (0.0, 1.522, 1.186)),
    ("H", (0.0, -1.522, 1.186)),
]


def test_pt2_correlation_spec_validation_and_identity() -> None:
    spec = PT2CorrelationSpec(Fraction(52, 100), Fraction(22, 100))
    assert spec.opposite_spin == Fraction(13, 25)
    assert spec.same_spin == Fraction(11, 50)
    assert spec.frozen_core is False
    prim = PT2CorrelationPrimitive(spec)
    assert prim.kind == "pt2_correlation"
    assert prim.derivative_capabilities == ("energy",)

    with pytest.raises(ValueError, match="at least one positive"):
        PT2CorrelationSpec(Fraction(0), Fraction(0))
    with pytest.raises(ValueError, match="nonnegative"):
        PT2CorrelationSpec(Fraction(-1, 10), Fraction(1, 10))
    with pytest.raises(TypeError, match="frozen_core"):
        PT2CorrelationSpec(Fraction(1, 4), Fraction(1, 4), frozen_core=1)  # type: ignore[arg-type]


def test_double_hybrid_and_d3_composite_catalog_entries() -> None:
    expected_dh = {
        "B2PLYP",
        "B2PLYP-D3(BJ)",
        "B2GPPLYP",
        "B2GPPLYP-D3(BJ)",
        "PBE0-DH",
        "DSDPBEP86",
        "DSDPBEP86-D3(BJ)",
        "DSDBLYP",
        "DSDBLYP-D3(BJ)",
        "R2SCAN0-DH",
    }
    assert expected_dh <= set(available_double_hybrids())

    # Automatic D4 resolution composes with the new double-hybrid base specs.
    for name in (
        "B2PLYP-D4(BJ-EEQ-ATM)",
        "B2GPPLYP-D4(BJ-EEQ-ATM)",
        "DSDPBEP86-D4(BJ-EEQ-ATM)",
        "DSDBLYP-D4(BJ-EEQ-ATM)",
        "R2SCAN0-DH-D4(BJ-EEQ-ATM)",
    ):
        ir = resolve_method(name)
        assert "pt2-correlation" in ir.requirements["operators"]
        assert "geometry-d4-bj-eeq" in ir.requirements["operators"]
        plan = compile_ks_execution_plan(ir)
        assert plan.pt2_correlation is not None
        assert any(isinstance(p, PT2CorrelationPrimitive) for p in plan.post_scf)

    # New D3(BJ) composites resolve cleanly as pure KS + D3(BJ).
    for name in (
        "BLYP-D3(BJ)",
        "SCAN-D3(BJ)",
        "R2SCAN-D3(BJ)",
        "R2SCANH-D3(BJ)",
        "R2SCAN0-D3(BJ)",
        "R2SCAN50-D3(BJ)",
    ):
        assert name in METHOD_CATALOG
        ir = resolve_method(name)
        assert "geometry-d3-bj" in ir.requirements["operators"]
        plan = compile_ks_execution_plan(ir)
        assert len(plan.post_scf) == 1

    # Helper lookup accepts both bare and suffixed names.
    assert d3_bj_spec_for_method("B2PLYP") == d3_bj_spec_for_method("B2PLYP-D3(BJ)")


def _pyscf_double_hybrid_reference(
    atoms_bohr: list[tuple[str, tuple[float, float, float]]],
    pyscf_xc: str,
    c_os: float,
    c_ss: float,
    *,
    basis: str = "sto-3g",
    spin: int = 0,
) -> tuple[float, float, float]:
    """Independent PySCF 2.x KS-orbital PT2 reference (E_KS, E_os, E_ss)."""
    pyscf = pytest.importorskip("pyscf")
    from pyscf import dft, mp

    mol = pyscf.M(
        atom=atoms_bohr,
        basis=basis,
        unit="Bohr",
        spin=spin,
        verbose=0,
    )
    if spin == 0:
        mf = dft.RKS(mol)
    else:
        mf = dft.UKS(mol)
    mf.xc = pyscf_xc
    mf.grids.level = 5
    mf.conv_tol = 1e-11
    mf.max_cycle = 100
    e_ks = float(mf.kernel())
    assert mf.converged

    if spin == 0:
        pt2 = mp.MP2(mf)
        pt2.kernel()
        # PySCF R-MP2 exposes e_corr_ss and e_corr_os via get_e_hf / scs split:
        # Compute exact E_os and E_ss directly from canonical KS MO integrals.
        t2 = pt2.t2
        mo_coeff = mf.mo_coeff
        nocc = mol.nelec[0]
        nvir = mo_coeff.shape[1] - nocc
        eri_mo = pyscf.ao2mo.general(
            mol,
            (
                mo_coeff[:, :nocc],
                mo_coeff[:, nocc:],
                mo_coeff[:, :nocc],
                mo_coeff[:, nocc:],
            ),
            compact=False,
        ).reshape(nocc, nvir, nocc, nvir)
        # eri_mo[i, a, j, b] = (ia|jb); t2[i, j, a, b] = (ia|jb) / (e_i + e_j - e_a - e_b)
        e_os = float(np.einsum("ijab,iajb->", t2, eri_mo))
        e_ss = float(
            np.einsum("ijab,iajb->", t2, eri_mo) - np.einsum("ijab,ibja->", t2, eri_mo)
        )
        assert abs((e_os + e_ss) - float(pt2.e_corr)) < 1e-12
    else:
        pt2 = mp.UMP2(mf)
        pt2.kernel()
        e_os = float(pt2.e_corr_os)
        e_ss = float(pt2.e_corr_ss)
        assert abs((e_os + e_ss) - float(pt2.e_corr)) < 1e-12
    return e_ks, e_os, e_ss


@pytest.mark.parametrize(
    ("method", "pyscf_xc", "c_os", "c_ss"),
    [
        ("B2PLYP", "0.53*HF + 0.47*B88, 0.73*LYP", 0.27, 0.27),
        ("B2GP-PLYP", "0.65*HF + 0.35*B88, 0.64*LYP", 0.36, 0.36),
        ("PBE0-DH", "0.5*HF + 0.5*PBE, 0.875*PBE", 0.125, 0.125),
        ("DSD-PBEP86", "0.69*HF + 0.31*PBE, 0.44*P86", 0.52, 0.22),
        ("DSD-BLYP", "0.69*HF + 0.31*B88, 0.54*LYP", 0.46, 0.37),
        ("R2SCAN0-DH", "0.5*HF + 0.5*R2SCAN, 0.875*R2SCAN", 0.125, 0.125),
    ],
)
def test_closed_shell_double_hybrids_match_pyscf_reference(
    method: str, pyscf_xc: str, c_os: float, c_ss: float
) -> None:
    res = evaluate_double_hybrid(
        H2O_BOHR,
        method,
        basis="sto-3g",
        energy_tolerance=1e-11,
        density_tolerance=1e-8,
    )
    assert isinstance(res, DoubleHybridResult)
    assert res.converged
    assert res.spin == "unpolarized"
    assert res.dispersion_energy == 0.0
    assert (
        abs(
            res.energy
            - (res.ks_energy + res.pt2_correlation_energy + res.dispersion_energy)
        )
        < 1e-14
    )

    ref_ks, ref_os, ref_ss = _pyscf_double_hybrid_reference(
        H2O_BOHR, pyscf_xc, c_os, c_ss, basis="sto-3g", spin=0
    )
    ref_total = ref_ks + c_os * ref_os + c_ss * ref_ss

    # Quadrature grid differs slightly between native grid and PySCF level-5 grid,
    # while PT2 spin channels on converged KS orbitals agree tightly.
    assert abs(res.ks_energy - ref_ks) < 2e-5
    assert abs(res.pt2_opposite_spin_energy - ref_os) < 2e-6
    assert abs(res.pt2_same_spin_energy - ref_ss) < 2e-6
    assert abs(res.energy - ref_total) < 2e-5


def test_open_shell_uks_double_hybrid_matches_pyscf_reference() -> None:
    res = evaluate_double_hybrid(
        NH2_BOHR,
        "DSD-PBEP86",
        basis="sto-3g",
        charge=0,
        multiplicity=2,
        energy_tolerance=1e-11,
        density_tolerance=1e-8,
    )
    assert res.converged
    assert res.spin == "polarized"
    assert res.pt2_opposite_spin_energy < -1e-3
    assert res.pt2_same_spin_energy < -1e-4

    ref_ks, ref_os, ref_ss = _pyscf_double_hybrid_reference(
        NH2_BOHR,
        "0.69*HF + 0.31*PBE, 0.44*P86",
        0.52,
        0.22,
        basis="sto-3g",
        spin=1,
    )
    assert abs(res.ks_energy - ref_ks) < 2e-5
    assert abs(res.pt2_opposite_spin_energy - ref_os) < 2e-6
    assert abs(res.pt2_same_spin_energy - ref_ss) < 2e-6
    assert abs(res.energy - (ref_ks + 0.52 * ref_os + 0.22 * ref_ss)) < 2e-5


def test_double_hybrid_dispersion_composites_add_exact_native_d3_and_d4() -> None:
    base = evaluate_double_hybrid(H2O_BOHR, "B2PLYP", basis="sto-3g")
    with_d3 = evaluate_double_hybrid(H2O_BOHR, "B2PLYP-D3(BJ)", basis="sto-3g")
    with_d4 = evaluate_double_hybrid(H2O_BOHR, "B2PLYP-D4(BJ-EEQ-ATM)", basis="sto-3g")

    zs = np.array([8, 1, 1], dtype=np.int32)
    xyz = np.array([pos for _, pos in H2O_BOHR], dtype=np.float64)
    ir_d3 = resolve_method("B2PLYP-D3(BJ)")
    ir_d4 = resolve_method("B2PLYP-D4(BJ-EEQ-ATM)")
    d3_only_ir = MethodIR(
        "B2PLYP-D3-ONLY",
        "unpolarized",
        tuple(
            p for p in ir_d3.primitives if not isinstance(p, PT2CorrelationPrimitive)
        ),
    )
    d4_only_ir = MethodIR(
        "B2PLYP-D4-ONLY",
        "unpolarized",
        tuple(
            p for p in ir_d4.primitives if not isinstance(p, PT2CorrelationPrimitive)
        ),
    )
    e_d3 = evaluate_d3_correction(d3_only_ir, zs, xyz).energy
    e_d4 = evaluate_d4_correction(d4_only_ir, zs, xyz, total_charge=0.0).energy

    assert abs(with_d3.dispersion_energy - e_d3) < 1e-14
    assert abs(with_d3.energy - (base.energy + e_d3)) < 1e-12
    assert abs(with_d4.dispersion_energy - e_d4) < 1e-14
    assert abs(with_d4.energy - (base.energy + e_d4)) < 1e-12

    # Custom user-composed MethodSpec works through the same exact path.
    custom = MethodSpec(
        "CUSTOM-PBE-DH",
        (("GGA_X_PBE", Fraction(1, 2)), ("GGA_C_PBE", Fraction(7, 8))),
        exact_exchange=Fraction(1, 2),
        pt2_correlation=PT2CorrelationSpec(Fraction(1, 8), Fraction(1, 8)),
    )
    custom_res = evaluate_double_hybrid(H2O_BOHR, custom, basis="sto-3g")
    pbe0_dh = evaluate_double_hybrid(H2O_BOHR, "PBE0-DH", basis="sto-3g")
    assert custom_res.method_identity == pbe0_dh.method_identity
    assert abs(custom_res.energy - pbe0_dh.energy) < 1e-12

    # Frozen-core specification and execution contract fail closed on mismatches.
    with pytest.raises(
        ValueError, match="requires a PT2CorrelationSpec with frozen_core=True"
    ):
        evaluate_double_hybrid(H2O_BOHR, "PBE0-DH", basis="sto-3g", frozen_core=1)
    fc_spec = MethodSpec(
        "PBE0-DH-FC",
        (("GGA_X_PBE", Fraction(1, 2)), ("GGA_C_PBE", Fraction(7, 8))),
        exact_exchange=Fraction(1, 2),
        pt2_correlation=PT2CorrelationSpec(
            Fraction(1, 8), Fraction(1, 8), frozen_core=True
        ),
    )
    with pytest.raises(ValueError, match="declares frozen_core=True"):
        evaluate_double_hybrid(H2O_BOHR, fc_spec, basis="sto-3g")
    with pytest.raises(ValueError, match="frozen_core"):
        evaluate_double_hybrid(H2O_BOHR, fc_spec, basis="sto-3g", frozen_core=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="ks_options must be KsOptions"):
        evaluate_double_hybrid(H2O_BOHR, "PBE0-DH", basis="sto-3g", ks_options="bad")  # type: ignore[arg-type]

    # Empty active excitation spaces (e.g. He/STO-3G with 0 virtuals, or all occupied frozen)
    # return zero PT2 spin energies cleanly on the restricted branch, while frozen_core > nocc fails.
    he_res = evaluate_double_hybrid(
        [("He", (0.0, 0.0, 0.0))], "PBE0-DH", basis="sto-3g"
    )
    assert he_res.pt2_opposite_spin_energy == 0.0
    assert he_res.pt2_same_spin_energy == 0.0
    all_frozen = evaluate_double_hybrid(
        H2O_BOHR, fc_spec, basis="sto-3g", frozen_core=5
    )
    assert all_frozen.pt2_opposite_spin_energy == 0.0
    assert all_frozen.pt2_same_spin_energy == 0.0
    with pytest.raises(RuntimeError, match="frozen_core|occupied|invalid"):
        evaluate_double_hybrid(H2O_BOHR, fc_spec, basis="sto-3g", frozen_core=6)


@pytest.mark.parametrize(
    ("selector", "dh_name", "atoms", "multiplicity"),
    [
        ("b2plyp-rks", "B2PLYP", H2O_BOHR, 1),
        ("b2plyp-d3(bj)-rks", "B2PLYP-D3(BJ)", H2O_BOHR, 1),
        ("b2plyp-d4(bj-eeq-atm)-rks", "B2PLYP-D4(BJ-EEQ-ATM)", H2O_BOHR, 1),
        ("b2gpplyp-rks", "B2GPPLYP", H2O_BOHR, 1),
        ("pbe0-dh-rks", "PBE0-DH", H2O_BOHR, 1),
        ("dsdblyp-rks", "DSDBLYP", H2O_BOHR, 1),
        ("dsdpbep86-rks", "DSDPBEP86", H2O_BOHR, 1),
        ("r2scan0-dh-rks", "R2SCAN0-DH", H2O_BOHR, 1),
        ("dsdpbep86-uks", "DSDPBEP86", NH2_BOHR, 2),
        ("b2plyp-d3(bj)-uks", "B2PLYP-D3(BJ)", NH2_BOHR, 2),
    ],
)
def test_native_calculator_double_hybrids_match_reference(
    selector: str,
    dh_name: str,
    atoms: list[tuple[str, tuple[float, float, float]]],
    multiplicity: int,
) -> None:
    """Native Calculator / named-KS C++ path matches evaluate_double_hybrid and stays energy-only."""
    calc = Calculator(
        method=selector,
        basis="sto-3g",
        device="cpu",
        energy_tolerance=1e-11,
        density_tolerance=1e-8,
    )
    atom_list = [Atom(symbol, position) for symbol, position in atoms]
    res = calc.singlepoint(
        atom_list,
        charge=0,
        multiplicity=multiplicity,
        properties=("energy",),
    )
    ref = evaluate_double_hybrid(
        atoms,
        dh_name,
        basis="sto-3g",
        charge=0,
        multiplicity=multiplicity,
        energy_tolerance=1e-11,
        density_tolerance=1e-8,
    )
    assert res.converged
    assert abs(res.energy - ref.energy) < 1e-11
    caps = method_capabilities(selector)
    assert caps.available
    with pytest.raises((ValueError, NotImplementedError, RuntimeError), match="forces"):
        calc.singlepoint(
            atom_list,
            charge=0,
            multiplicity=multiplicity,
            properties=("energy", "forces"),
        )
