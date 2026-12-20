"""Acceptance tests for documented CCSD/CCSD(T) singles-amplitude T1 diagnostics (#3786)."""

from __future__ import annotations

import ctypes as ct
import functools
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest
from generativeqc import Atom, Calculator, CcSinglesDiagnostic, _native
from generativeqc._result_translation import (
    read_cc_t1_diagnostic,
    read_correlation_result,
)

ANGSTROM_TO_BOHR = 1.0 / 0.529177210903

H2O_ATOMS = (
    ("O", (0.0, 0.0, 0.0)),
    ("H", (0.0, 1.43, 1.11)),
    ("H", (0.0, -1.43, 1.11)),
)
HF_ATOMS = (
    ("H", (0.0, 0.0, 0.0)),
    ("F", (0.0, 0.0, 1.7328)),
)
CO_ATOMS = (
    ("C", (0.0, 0.0, 0.0)),
    ("O", (0.0, 0.0, 2.132)),
)
OH_ATOMS = (
    ("O", (0.0, 0.0, 0.0)),
    ("H", (0.0, 0.0, 1.83)),
)
NH2_ATOMS = (
    ("N", (0.0, 0.0, 0.0)),
    ("H", (0.0, 1.49, 1.18)),
    ("H", (0.0, -1.49, 1.18)),
)
O2_ATOMS = (
    ("O", (0.0, 0.0, 0.0)),
    ("O", (0.0, 0.0, 2.28)),
)


def _pyscf_mol(
    atoms: tuple[tuple[str, tuple[float, float, float]], ...],
    basis: str = "sto-3g",
    *,
    charge: int = 0,
    multiplicity: int = 1,
) -> object:
    pyscf_gto = pytest.importorskip("pyscf.gto")
    mol = pyscf_gto.Mole()
    mol.atom = [(symbol, coords) for symbol, coords in atoms]
    mol.unit = "Bohr"
    mol.basis = basis
    mol.charge = charge
    mol.spin = multiplicity - 1
    mol.verbose = 0
    mol.build()
    return mol


@functools.lru_cache(maxsize=32)
def _pyscf_restricted_reference(
    atoms: tuple[tuple[str, tuple[float, float, float]], ...],
    frozen_core: int,
    auxbasis: str | None,
) -> tuple[int, float, float]:
    """Run PySCF RHF + (DF-)CCSD once per configuration and return (N_corr, ||t1||_F, T1)."""
    pyscf_scf = pytest.importorskip("pyscf.scf")
    pyscf_cc = pytest.importorskip("pyscf.cc")

    mol = _pyscf_mol(atoms, basis="sto-3g")
    mf = pyscf_scf.RHF(mol)
    mf.conv_tol = 1e-13
    mf.max_cycle = 200
    mf.kernel()
    assert mf.converged
    mycc = pyscf_cc.CCSD(mf, frozen=frozen_core if frozen_core else None)
    if auxbasis is not None:
        mycc = mycc.density_fit(auxbasis=auxbasis)
    mycc.max_cycle = 200
    mycc.conv_tol = 1e-12
    mycc.conv_tol_normt = 1e-10
    mycc.kernel()
    assert mycc.converged
    return (
        2 * int(mycc.t1.shape[0]),
        float(np.linalg.norm(mycc.t1)),
        float(mycc.get_t1_diagnostic()),
    )


@functools.lru_cache(maxsize=32)
def _pyscf_unrestricted_reference(
    atoms: tuple[tuple[str, tuple[float, float, float]], ...],
    multiplicity: int,
    frozen_core: int,
    auxbasis: str | None,
    init_guess: str = "minao",
) -> tuple[float, CcSinglesDiagnostic]:
    """Run PySCF UHF + (DF-)UCCSD once per configuration and return (E_uhf, CcSinglesDiagnostic)."""
    pyscf_scf = pytest.importorskip("pyscf.scf")
    pyscf_cc = pytest.importorskip("pyscf.cc")

    mol = _pyscf_mol(atoms, basis="sto-3g", multiplicity=multiplicity)
    mf = pyscf_scf.UHF(mol)
    mf.init_guess = init_guess
    mf.conv_tol = 1e-13
    mf.max_cycle = 200
    mf.kernel()
    assert mf.converged
    mycc = pyscf_cc.UCCSD(mf, frozen=frozen_core if frozen_core else None)
    if auxbasis is not None:
        mycc = mycc.density_fit(auxbasis=auxbasis)
    mycc.max_cycle = 200
    mycc.conv_tol = 1e-12
    mycc.conv_tol_normt = 1e-9
    mycc.kernel()
    assert mycc.converged
    t1a, t1b = mycc.t1
    return float(mf.e_tot), CcSinglesDiagnostic.from_unrestricted_amplitudes(t1a, t1b)


def _prepare_c_owner(
    calc: Calculator,
    atoms: tuple[tuple[str, tuple[float, float, float]], ...],
    *,
    charge: int = 0,
    multiplicity: int = 1,
) -> tuple[ct.c_void_p, ct.c_void_p]:
    native_atoms = tuple(Atom.from_value(atom) for atom in atoms)
    lib = calc._library
    context = ct.c_void_p()
    system = ct.c_void_p()
    aux_system = ct.c_void_p()
    calculation = ct.c_void_p()
    ctx_desc = calc._context_descriptor()
    _native.check(
        lib, lib.generativeqc_context_create(ct.byref(ctx_desc), ct.byref(context))
    )
    try:
        system = calc._create_native_system(context, native_atoms, charge, multiplicity)
        if calc._auxiliary_basis is not None:
            aux_system = calc._create_native_system(
                context, native_atoms, charge, multiplicity, basis=calc._auxiliary_basis
            )
        method_desc = calc._method_descriptor(
            auxiliary_basis=aux_system if aux_system else None
        )
        _native.check(
            lib,
            lib.generativeqc_calculation_prepare(
                context, system, ct.byref(method_desc), ct.byref(calculation)
            ),
            context=context,
        )
    except Exception:
        lib.generativeqc_context_destroy(context)
        raise
    finally:
        if aux_system:
            lib.generativeqc_system_destroy(aux_system)
        if system:
            lib.generativeqc_system_destroy(system)
    return context, calculation


# ---------------------------------------------------------------------------
# AC1: Analytic / hand-checked formulas and symmetry-preserving singlet limit
# ---------------------------------------------------------------------------


def test_analytic_restricted_t1_formula() -> None:
    """Closed-shell restricted T1 equals ||t1||_F / sqrt(2 * n_occ_act)."""
    # ||t1||_F = sqrt(0.03^2 + 0.04^2 + 0.12^2) = sqrt(0.0169) = 0.13
    # N_corr = 2 * 2 = 4  =>  T1 = 0.13 / sqrt(4) = 0.065
    t1 = np.array([[0.03, 0.04, 0.0], [0.0, 0.12, 0.0]], dtype=np.float64)
    diag = CcSinglesDiagnostic.from_restricted_amplitudes(t1)

    assert diag.correlated_electrons == 4
    assert diag.normalization == "restricted_spatial"
    assert diag.t1_alpha_norm is None
    assert diag.t1_beta_norm is None
    assert diag.t1_norm == pytest.approx(0.13, rel=0.0, abs=1e-15)
    assert diag.t1_diagnostic == pytest.approx(0.065, rel=0.0, abs=1e-15)

    payload = diag.to_payload()
    assert json.loads(json.dumps(payload)) == payload
    assert payload == {
        "t1_diagnostic": diag.t1_diagnostic,
        "t1_norm": diag.t1_norm,
        "correlated_electrons": 4,
        "normalization": "restricted_spatial",
        "t1_alpha_norm": None,
        "t1_beta_norm": None,
    }


def test_analytic_unrestricted_t1_formula_including_singly_occupied() -> None:
    """Open-shell unrestricted T1 combines alpha/beta norms and all active electrons."""
    # Triplet-like active space: n_alpha_act = 3, n_beta_act = 1 => N_corr = 4
    # ||t1_alpha||_F = 0.06, ||t1_beta||_F = 0.08
    # ||t1_spin||_F = hypot(0.06, 0.08) = 0.10
    # T1 = 0.10 / sqrt(2 * 4) = 0.10 / sqrt(8)
    t1_alpha = np.array(
        [[0.06, 0.0], [0.0, 0.0], [0.0, 0.0]],
        dtype=np.float64,
    )
    t1_beta = np.array([[0.0, 0.08]], dtype=np.float64)
    diag = CcSinglesDiagnostic.from_unrestricted_amplitudes(t1_alpha, t1_beta)

    assert diag.correlated_electrons == 4
    assert diag.normalization == "unrestricted_spin_orbital"
    assert diag.t1_alpha_norm == pytest.approx(0.06, rel=0.0, abs=1e-15)
    assert diag.t1_beta_norm == pytest.approx(0.08, rel=0.0, abs=1e-15)
    assert diag.t1_norm == pytest.approx(0.10, rel=0.0, abs=1e-15)
    assert diag.t1_diagnostic == pytest.approx(
        0.10 / math.sqrt(8.0), rel=0.0, abs=1e-15
    )

    # Single active alpha electron (n_beta_act == 0, e.g. 1-electron radical)
    one_e = CcSinglesDiagnostic.from_unrestricted_amplitudes(
        np.array([[0.03, 0.04]], dtype=np.float64),
        np.zeros((0, 3), dtype=np.float64),
    )
    assert one_e.correlated_electrons == 1
    assert one_e.t1_alpha_norm == pytest.approx(0.05, rel=0.0, abs=1e-15)
    assert one_e.t1_beta_norm == pytest.approx(0.0, rel=0.0, abs=1e-15)
    assert one_e.t1_norm == pytest.approx(0.05, rel=0.0, abs=1e-15)
    assert one_e.t1_diagnostic == pytest.approx(
        0.05 / math.sqrt(2.0), rel=0.0, abs=1e-15
    )


def test_analytic_symmetry_preserving_vs_broken_symmetry_singlet() -> None:
    """Unrestricted T1 recovers restricted T1 in the symmetry-preserving limit only."""
    t1_spatial = np.array(
        [[0.015, -0.020, 0.005], [0.010, 0.004, -0.012]],
        dtype=np.float64,
    )
    restricted = CcSinglesDiagnostic.from_restricted_amplitudes(t1_spatial)
    symmetric_unrestricted = CcSinglesDiagnostic.from_unrestricted_amplitudes(
        t1_spatial, t1_spatial
    )

    assert (
        symmetric_unrestricted.correlated_electrons == restricted.correlated_electrons
    )
    assert symmetric_unrestricted.t1_alpha_norm == pytest.approx(
        restricted.t1_norm, rel=0.0, abs=1e-15
    )
    assert symmetric_unrestricted.t1_beta_norm == pytest.approx(
        restricted.t1_norm, rel=0.0, abs=1e-15
    )
    assert symmetric_unrestricted.t1_norm == pytest.approx(
        math.sqrt(2.0) * restricted.t1_norm, rel=0.0, abs=1e-15
    )
    assert symmetric_unrestricted.t1_diagnostic == pytest.approx(
        restricted.t1_diagnostic, rel=0.0, abs=1e-15
    )

    # Broken-symmetry singlet (n_alpha == n_beta, t1_alpha != t1_beta)
    t1_beta_broken = t1_spatial * 2.5
    broken = CcSinglesDiagnostic.from_unrestricted_amplitudes(
        t1_spatial, t1_beta_broken
    )
    expected_spin_norm = math.hypot(
        float(np.linalg.norm(t1_spatial)), float(np.linalg.norm(t1_beta_broken))
    )
    assert broken.correlated_electrons == restricted.correlated_electrons
    assert broken.t1_norm == pytest.approx(expected_spin_norm, rel=0.0, abs=1e-15)
    assert broken.t1_diagnostic == pytest.approx(
        expected_spin_norm / math.sqrt(2.0 * broken.correlated_electrons),
        rel=0.0,
        abs=1e-15,
    )
    assert not math.isclose(
        broken.t1_diagnostic, restricted.t1_diagnostic, rel_tol=1e-3
    )


def test_analytic_t1_rejects_zero_electrons_and_invalid_inputs() -> None:
    """Zero correlated electrons, non-2D shapes, complex, and non-finite inputs fail closed."""
    with pytest.raises(ValueError, match="at least one active occupied"):
        CcSinglesDiagnostic.from_restricted_amplitudes(np.zeros((0, 4)))
    with pytest.raises(ValueError, match="at least one active correlated electron"):
        CcSinglesDiagnostic.from_unrestricted_amplitudes(
            np.zeros((0, 4)), np.zeros((0, 4))
        )
    with pytest.raises(ValueError, match="2D"):
        CcSinglesDiagnostic.from_restricted_amplitudes(np.zeros((4,)))
    with pytest.raises(ValueError, match="2D"):
        CcSinglesDiagnostic.from_unrestricted_amplitudes(
            np.zeros((2, 2)), np.zeros((2,))
        )
    with pytest.raises(ValueError, match="finite"):
        CcSinglesDiagnostic.from_restricted_amplitudes(np.array([[np.nan, 0.0]]))
    with pytest.raises(ValueError, match="finite"):
        CcSinglesDiagnostic.from_unrestricted_amplitudes(
            np.array([[0.1]]), np.array([[np.inf]])
        )
    with pytest.raises(ValueError, match="real-valued"):
        CcSinglesDiagnostic.from_restricted_amplitudes(np.array([[0.1 + 0.2j]]))


@pytest.mark.parametrize("scale", (1e-200, 1e200))
def test_analytic_t1_extreme_scales_avoid_underflow_and_overflow(scale: float) -> None:
    """Scaled Frobenius accumulation stays accurate at extreme finite IEEE-754 scales."""
    restricted = CcSinglesDiagnostic.from_restricted_amplitudes(
        np.array([[3.0 * scale, 4.0 * scale]], dtype=np.float64)
    )
    assert restricted.correlated_electrons == 2
    assert restricted.t1_norm == pytest.approx(5.0 * scale, rel=1e-12, abs=0.0)
    assert restricted.t1_diagnostic == pytest.approx(
        (5.0 * scale) / math.sqrt(2.0), rel=1e-12, abs=0.0
    )

    unrestricted = CcSinglesDiagnostic.from_unrestricted_amplitudes(
        np.array([[3.0 * scale, 0.0]], dtype=np.float64),
        np.array([[0.0, 4.0 * scale]], dtype=np.float64),
    )
    assert unrestricted.correlated_electrons == 2
    assert unrestricted.t1_alpha_norm == pytest.approx(3.0 * scale, rel=1e-12, abs=0.0)
    assert unrestricted.t1_beta_norm == pytest.approx(4.0 * scale, rel=1e-12, abs=0.0)
    assert unrestricted.t1_norm == pytest.approx(5.0 * scale, rel=1e-12, abs=0.0)
    assert unrestricted.t1_diagnostic == pytest.approx(
        (5.0 * scale) / math.sqrt(4.0), rel=1e-12, abs=0.0
    )


def test_result_translation_t1_detached_and_unavailable() -> None:
    """Missing native symbols and STATUS_NOT_IMPLEMENTED decode cleanly to None."""
    empty_lib = SimpleNamespace()
    assert read_cc_t1_diagnostic(empty_lib, None) is None
    assert read_cc_t1_diagnostic(empty_lib, None, index=0) is None

    unavail_lib = SimpleNamespace(
        generativeqc_calculation_get_correlation_diagnostic=lambda *args: 0,
        generativeqc_calculation_get_cc_t1_diagnostic_v1=lambda *args: (
            _native.STATUS_NOT_IMPLEMENTED
        ),
    )
    corr = read_correlation_result(unavail_lib, None)
    assert corr is not None
    assert corr.t1_diagnostic is None
    assert corr.t1_norm is None
    assert corr.correlated_electrons is None
    assert corr.singles_diagnostic is None

    def populate_t1(_owner: object, out_ptr: object) -> int:
        diag = ct.cast(out_ptr, ct.POINTER(_native.CcT1Diagnostic)).contents
        assert diag.struct_size == ct.sizeof(_native.CcT1Diagnostic)
        assert diag.abi_version == _native.ABI_VERSION
        diag.unrestricted = 1
        diag.correlated_electrons = 5
        diag.t1_alpha_norm = 0.03
        diag.t1_beta_norm = 0.04
        diag.t1_norm = 0.05
        diag.t1_diagnostic = 0.05 / math.sqrt(10.0)
        return _native.STATUS_SUCCESS

    populated_lib = SimpleNamespace(
        generativeqc_calculation_get_correlation_diagnostic=lambda *args: 0,
        generativeqc_calculation_get_mp2_component_diagnostic_v1=lambda *args: 0,
        generativeqc_calculation_get_cc_t1_diagnostic_v1=populate_t1,
    )
    corr_cc = read_correlation_result(populated_lib, None)
    assert corr_cc is not None
    assert corr_cc.correlated_electrons == 5
    assert corr_cc.t1_norm == pytest.approx(0.05)
    assert corr_cc.t1_alpha_norm == pytest.approx(0.03)
    assert corr_cc.t1_beta_norm == pytest.approx(0.04)
    assert corr_cc.t1_normalization == "unrestricted_spin_orbital"
    assert corr_cc.singles_diagnostic is not None
    assert corr_cc.singles_diagnostic.t1_diagnostic == pytest.approx(
        0.05 / math.sqrt(10.0)
    )

    # MP2 companion queries must never attach CC T1 diagnostics.
    corr_mp2_comp = read_correlation_result(populated_lib, None, mp2_component=True)
    assert corr_mp2_comp is not None
    assert corr_mp2_comp.t1_diagnostic is None
    assert corr_mp2_comp.singles_diagnostic is None


def test_native_symmetry_preserving_singlet_uccsd_matches_rccsd() -> None:
    """In a symmetry-preserving closed-shell singlet, native UCCSD matches RCCSD T1."""
    rccsd = Calculator(
        method="rccsd",
        basis="sto-3g",
        device="cpu",
        ccsd_energy_tolerance=1e-13,
        ccsd_residual_tolerance=1e-11,
        initial_guess=None,
    ).singlepoint(HF_ATOMS, properties=("energy",))
    uccsd = Calculator(
        method="uccsd",
        basis="sto-3g",
        device="cpu",
        ccsd_energy_tolerance=1e-13,
        ccsd_residual_tolerance=1e-11,
        initial_guess=None,
    ).singlepoint(HF_ATOMS, properties=("energy",))

    rc = rccsd.correlation
    uc = uccsd.correlation
    assert rc is not None and uc is not None
    assert rc.correlated_electrons == uc.correlated_electrons == 10
    assert rc.t1_normalization == "restricted_spatial"
    assert uc.t1_normalization == "unrestricted_spin_orbital"
    assert rc.t1_alpha_norm is None and rc.t1_beta_norm is None
    assert uc.t1_alpha_norm == pytest.approx(rc.t1_norm, abs=1e-9)
    assert uc.t1_beta_norm == pytest.approx(rc.t1_norm, abs=1e-9)
    assert uc.t1_norm == pytest.approx(math.sqrt(2.0) * rc.t1_norm, abs=1e-9)
    assert uc.t1_diagnostic == pytest.approx(rc.t1_diagnostic, abs=1e-9)


# ---------------------------------------------------------------------------
# AC2: Independent PySCF cross-checks (closed-shell, open-shell, exact & DF,
# all-electron & frozen_core)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("method", ("rccsd", "rccsd(t)"))
@pytest.mark.parametrize(
    ("name", "atoms", "frozen_core"),
    (
        ("h2o_ae", H2O_ATOMS, 0),
        ("h2o_fc", H2O_ATOMS, 1),
        ("hf_ae", HF_ATOMS, 0),
        ("hf_fc", HF_ATOMS, 1),
        ("co_ae", CO_ATOMS, 0),
        ("co_fc", CO_ATOMS, 2),
    ),
)
def test_restricted_exact_cc_t1_matches_pyscf(
    method: str,
    name: str,
    atoms: tuple[tuple[str, tuple[float, float, float]], ...],
    frozen_core: int,
) -> None:
    """Exact restricted CCSD and CCSD(T) T1, ||t1||_F, and N_corr match PySCF."""
    _ = name
    expected_n_corr, expected_norm, expected_t1 = _pyscf_restricted_reference(
        atoms, frozen_core, None
    )

    calc = Calculator(
        method=method,
        basis="sto-3g",
        device="cpu",
        ccsd_frozen_core=frozen_core,
        energy_tolerance=1e-13,
        density_tolerance=1e-11,
        ccsd_energy_tolerance=1e-13,
        ccsd_residual_tolerance=1e-11,
        initial_guess=None,
    )
    result = calc.singlepoint(atoms, properties=("energy",))
    corr = result.correlation
    assert result.converged and corr is not None
    assert corr.singles_diagnostic is not None
    assert corr.correlated_electrons == expected_n_corr
    assert corr.t1_normalization == "restricted_spatial"
    assert corr.t1_alpha_norm is None
    assert corr.t1_beta_norm is None
    assert corr.t1_norm == pytest.approx(expected_norm, abs=1e-8)
    assert corr.t1_diagnostic == pytest.approx(expected_t1, abs=1e-8)
    assert corr.singles_diagnostic.t1_diagnostic == corr.t1_diagnostic
    assert corr.singles_diagnostic.t1_norm == corr.t1_norm
    assert corr.singles_diagnostic.correlated_electrons == corr.correlated_electrons


@pytest.mark.parametrize(
    ("atoms", "frozen_core"),
    (
        (H2O_ATOMS, 0),
        (H2O_ATOMS, 1),
        (HF_ATOMS, 1),
    ),
)
def test_restricted_df_ccsdt_cpu_t1_matches_pyscf(
    atoms: tuple[tuple[str, tuple[float, float, float]], ...],
    frozen_core: int,
) -> None:
    """CPU DF-RCCSD(T) reports the restricted spatial T1 convention matching PySCF."""
    expected_n_corr, expected_norm, expected_t1 = _pyscf_restricted_reference(
        atoms, frozen_core, "sto-3g"
    )

    calc = Calculator(
        method="df-ccsd(t)",
        basis="sto-3g",
        auxiliary_basis="sto-3g",
        density_fitting="cpu",
        device="cpu",
        ccsd_frozen_core=frozen_core,
        energy_tolerance=1e-13,
        density_tolerance=1e-11,
        ccsd_energy_tolerance=1e-13,
        ccsd_residual_tolerance=1e-11,
        initial_guess=None,
    )
    result = calc.singlepoint(atoms, properties=("energy",))
    corr = result.correlation
    assert result.converged and corr is not None
    assert corr.singles_diagnostic is not None
    assert corr.t1_normalization == "restricted_spatial"
    assert corr.t1_alpha_norm is None
    assert corr.t1_beta_norm is None
    assert corr.correlated_electrons == expected_n_corr
    assert corr.t1_norm == pytest.approx(expected_norm, abs=1e-7)
    assert corr.t1_diagnostic == pytest.approx(expected_t1, abs=1e-7)


@pytest.mark.parametrize(
    ("method", "name", "atoms", "multiplicity", "init_guess"),
    (
        ("uccsd", "oh_doublet", OH_ATOMS, 2, "minao"),
        ("uccsd(t)", "oh_doublet", OH_ATOMS, 2, "minao"),
        ("uccsd", "nh2_doublet", NH2_ATOMS, 2, "minao"),
        ("uccsd(t)", "nh2_doublet", NH2_ATOMS, 2, "minao"),
        ("uccsd", "o2_triplet", O2_ATOMS, 3, "1e"),
    ),
)
def test_unrestricted_exact_cc_t1_matches_pyscf(
    method: str,
    name: str,
    atoms: tuple[tuple[str, tuple[float, float, float]], ...],
    multiplicity: int,
    init_guess: str,
) -> None:
    """Exact unrestricted UCCSD and UCCSD(T) spin-block norms, N_corr, and T1 match PySCF."""
    _ = name
    expected_uhf, expected_ref = _pyscf_unrestricted_reference(
        atoms, multiplicity, 0, None, init_guess=init_guess
    )

    calc = Calculator(
        method=method,
        basis="sto-3g",
        device="cpu",
        energy_tolerance=1e-13,
        density_tolerance=1e-11,
        ccsd_max_iterations=200,
        ccsd_energy_tolerance=1e-13,
        ccsd_residual_tolerance=1e-11,
        initial_guess=None,
    )
    result = calc.singlepoint(atoms, multiplicity=multiplicity, properties=("energy",))
    corr = result.correlation
    assert result.converged and corr is not None
    assert corr.reference_energy == pytest.approx(expected_uhf, abs=1e-6)
    assert corr.singles_diagnostic is not None
    assert corr.t1_normalization == "unrestricted_spin_orbital"
    assert corr.correlated_electrons == expected_ref.correlated_electrons
    assert corr.t1_alpha_norm == pytest.approx(expected_ref.t1_alpha_norm, abs=1e-7)
    assert corr.t1_beta_norm == pytest.approx(expected_ref.t1_beta_norm, abs=1e-7)
    assert corr.t1_norm == pytest.approx(expected_ref.t1_norm, abs=1e-7)
    assert corr.t1_diagnostic == pytest.approx(expected_ref.t1_diagnostic, abs=1e-7)


@pytest.mark.parametrize("method", ("uccsd", "uccsd(t)"))
@pytest.mark.parametrize(
    ("atoms", "multiplicity", "frozen_core"),
    (
        (OH_ATOMS, 2, 0),
        (OH_ATOMS, 2, 1),
        (NH2_ATOMS, 2, 1),
    ),
)
def test_unrestricted_df_cc_frozen_core_t1_matches_pyscf(
    method: str,
    atoms: tuple[tuple[str, tuple[float, float, float]], ...],
    multiplicity: int,
    frozen_core: int,
) -> None:
    """DF-UCCSD and DF-UCCSD(T) all-electron and frozen-core T1 match PySCF."""
    expected_uhf, expected_ref = _pyscf_unrestricted_reference(
        atoms, multiplicity, frozen_core, "sto-3g"
    )

    calc = Calculator(
        method=method,
        basis="sto-3g",
        auxiliary_basis="sto-3g",
        density_fitting="cpu",
        device="cpu",
        ccsd_frozen_core=frozen_core,
        energy_tolerance=1e-13,
        density_tolerance=1e-11,
        ccsd_max_iterations=200,
        ccsd_energy_tolerance=1e-13,
        ccsd_residual_tolerance=1e-11,
        initial_guess=None,
    )
    result = calc.singlepoint(atoms, multiplicity=multiplicity, properties=("energy",))
    corr = result.correlation
    assert result.converged and corr is not None
    assert corr.reference_energy == pytest.approx(expected_uhf, abs=1e-6)
    assert corr.singles_diagnostic is not None
    assert corr.t1_normalization == "unrestricted_spin_orbital"
    assert corr.correlated_electrons == expected_ref.correlated_electrons
    assert corr.t1_alpha_norm == pytest.approx(expected_ref.t1_alpha_norm, abs=1e-7)
    assert corr.t1_beta_norm == pytest.approx(expected_ref.t1_beta_norm, abs=1e-7)
    assert corr.t1_norm == pytest.approx(expected_ref.t1_norm, abs=1e-7)
    assert corr.t1_diagnostic == pytest.approx(expected_ref.t1_diagnostic, abs=1e-7)


# ---------------------------------------------------------------------------
# AC3: Non-converged CC, MP2, and C ABI contract checks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("method", ("rccsd", "rccsd(t)"))
def test_nonconverged_restricted_c_api_never_publishes_partial_t1(method: str) -> None:
    """Unconverged RCCSD/RCCSD(T) retains residual state but never publishes T1."""
    calc = Calculator(
        method=method,
        basis="sto-3g",
        device="cpu",
        ccsd_max_iterations=1,
        ccsd_energy_tolerance=1e-13,
        ccsd_residual_tolerance=1e-11,
        initial_guess=None,
    )
    context, calculation = _prepare_c_owner(calc, H2O_ATOMS)
    try:
        out = _native.ResultDescriptor()
        out.struct_size = ct.sizeof(out)
        out.abi_version = _native.ABI_VERSION
        status = calc._library.generativeqc_calculation_execute(
            calculation, ct.byref(out)
        )
        assert status == _native.STATUS_NOT_CONVERGED
        assert not out.converged

        # Correlation diagnostic itself is retained for residual inspection...
        corr_diag = _native.CorrelationDiagnostic()
        corr_diag.struct_size = ct.sizeof(corr_diag)
        corr_diag.abi_version = _native.ABI_VERSION
        assert (
            calc._library.generativeqc_calculation_get_correlation_diagnostic(
                calculation, ct.byref(corr_diag)
            )
            == _native.STATUS_SUCCESS
        )

        # ...but T1 diagnostic must NEVER be published on non-convergence.
        assert (
            calc._library.generativeqc_calculation_get_cc_t1_diagnostic_v1(
                calculation, None
            )
            == _native.STATUS_NOT_IMPLEMENTED
        )
        t1_diag = _native.CcT1Diagnostic()
        t1_diag.struct_size = ct.sizeof(t1_diag)
        t1_diag.abi_version = _native.ABI_VERSION
        t1_diag.t1_diagnostic = -999.0
        t1_diag.correlated_electrons = 999
        assert (
            calc._library.generativeqc_calculation_get_cc_t1_diagnostic_v1(
                calculation, ct.byref(t1_diag)
            )
            == _native.STATUS_NOT_IMPLEMENTED
        )
        assert t1_diag.t1_diagnostic == -999.0
        assert t1_diag.correlated_electrons == 999
    finally:
        calc._library.generativeqc_calculation_destroy(calculation)
        calc._library.generativeqc_context_destroy(context)


@pytest.mark.parametrize(
    ("method", "density_fitting", "auxiliary_basis"),
    (
        ("uccsd", "none", None),
        ("uccsd", "cpu", "sto-3g"),
    ),
)
def test_nonconverged_unrestricted_c_api_never_publishes_partial_t1(
    method: str, density_fitting: str, auxiliary_basis: str | None
) -> None:
    """Unconverged exact and DF UCCSD never publish partial T1 values."""
    calc = Calculator(
        method=method,
        basis="sto-3g",
        auxiliary_basis=auxiliary_basis,
        density_fitting=density_fitting,
        device="cpu",
        ccsd_max_iterations=1,
        ccsd_energy_tolerance=1e-13,
        ccsd_residual_tolerance=1e-11,
        initial_guess=None,
    )
    context, calculation = _prepare_c_owner(calc, OH_ATOMS, multiplicity=2)
    try:
        out = _native.ResultDescriptor()
        out.struct_size = ct.sizeof(out)
        out.abi_version = _native.ABI_VERSION
        status = calc._library.generativeqc_calculation_execute(
            calculation, ct.byref(out)
        )
        assert status == _native.STATUS_NOT_CONVERGED
        assert (
            calc._library.generativeqc_calculation_get_cc_t1_diagnostic_v1(
                calculation, None
            )
            == _native.STATUS_NOT_IMPLEMENTED
        )
    finally:
        calc._library.generativeqc_calculation_destroy(calculation)
        calc._library.generativeqc_context_destroy(context)


@pytest.mark.parametrize("method", ("rccsd", "rccsd(t)"))
def test_batch_converged_and_nonconverged_t1_behavior(method: str) -> None:
    """Batch CC publishes T1 on converged items and omits it on non-converged items."""
    calc_ok = Calculator(
        method=method,
        basis="sto-3g",
        device="cpu",
        ccsd_energy_tolerance=1e-13,
        ccsd_residual_tolerance=1e-11,
        initial_guess=None,
    )
    sp = calc_ok.singlepoint(H2O_ATOMS, properties=("energy",))
    with calc_ok.prepare_batch([H2O_ATOMS]) as batch:
        batch_res = batch.execute(properties=("energy",), strict=False)
    assert len(batch_res.items) == 1
    item_ok = batch_res.items[0]
    assert item_ok.converged and item_ok.correlation is not None
    assert sp.correlation is not None
    assert item_ok.correlation.singles_diagnostic == sp.correlation.singles_diagnostic

    calc_fail = Calculator(
        method=method,
        basis="sto-3g",
        device="cpu",
        ccsd_max_iterations=1,
        ccsd_energy_tolerance=1e-13,
        ccsd_residual_tolerance=1e-11,
        initial_guess=None,
    )
    with calc_fail.prepare_batch([H2O_ATOMS]) as batch:
        batch_fail = batch.execute(properties=("energy",), strict=False)
    item_fail = batch_fail.items[0]
    assert not item_fail.converged
    assert item_fail.status == _native.STATUS_NOT_CONVERGED
    assert item_fail.correlation is not None
    assert item_fail.correlation.t1_diagnostic is None
    assert item_fail.correlation.t1_norm is None
    assert item_fail.correlation.correlated_electrons is None
    assert item_fail.correlation.t1_normalization is None
    assert item_fail.correlation.singles_diagnostic is None


def test_mp2_and_companions_never_publish_t1_and_c_abi_validates_descriptor() -> None:
    """MP2/UMP2 and MP2 companions never publish T1; C API validates ABI headers."""
    mp2_res = Calculator(
        method="mp2", basis="sto-3g", device="cpu", initial_guess=None
    ).singlepoint(H2O_ATOMS, properties=("energy",))
    assert mp2_res.correlation is not None
    assert mp2_res.correlation.t1_diagnostic is None
    assert mp2_res.correlation.singles_diagnostic is None

    ump2_res = Calculator(
        method="ump2", basis="sto-3g", device="cpu", initial_guess=None
    ).singlepoint(OH_ATOMS, multiplicity=2, properties=("energy",))
    assert ump2_res.correlation is not None
    assert ump2_res.correlation.t1_diagnostic is None
    assert ump2_res.correlation.singles_diagnostic is None

    comp_calc = Calculator(
        method="ccsd(t)",
        basis="sto-3g",
        device="cpu",
        ccsd_energy_tolerance=1e-13,
        ccsd_residual_tolerance=1e-11,
        initial_guess=None,
    )
    group = comp_calc.singlepoint_components(
        H2O_ATOMS, companions=("rhf", "mp2"), properties=("energy",)
    )
    assert group["mp2"].correlation is not None
    assert group["mp2"].correlation.t1_diagnostic is None
    assert group["mp2"].correlation.singles_diagnostic is None
    assert group["ccsd(t)"].correlation is not None
    assert group["ccsd(t)"].correlation.t1_diagnostic is not None
    assert group["ccsd(t)"].correlation.correlated_electrons == 10

    # Direct C ABI probe and mismatch checks on a converged owner
    context, calculation = _prepare_c_owner(comp_calc, H2O_ATOMS)
    try:
        out = _native.ResultDescriptor()
        out.struct_size = ct.sizeof(out)
        out.abi_version = _native.ABI_VERSION
        _native.check(
            comp_calc._library,
            comp_calc._library.generativeqc_calculation_execute(
                calculation, ct.byref(out)
            ),
            context=context,
        )
        assert (
            comp_calc._library.generativeqc_calculation_get_cc_t1_diagnostic_v1(
                calculation, None
            )
            == _native.STATUS_SUCCESS
        )
        bad = _native.CcT1Diagnostic()
        bad.struct_size = ct.sizeof(bad) - 4
        bad.abi_version = _native.ABI_VERSION
        assert (
            comp_calc._library.generativeqc_calculation_get_cc_t1_diagnostic_v1(
                calculation, ct.byref(bad)
            )
            == _native.STATUS_ABI_MISMATCH
        )
        assert (
            comp_calc._library.generativeqc_calculation_get_cc_t1_diagnostic_v1(
                None, None
            )
            == _native.STATUS_INVALID_ARGUMENT
        )
    finally:
        comp_calc._library.generativeqc_calculation_destroy(calculation)
        comp_calc._library.generativeqc_context_destroy(context)
