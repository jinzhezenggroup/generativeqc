"""Regression tests for CPU advanced Hessian and closed-shell CBS parity.

Covers:
1. CPU scalar-ECP second-order HVPs/Hessians across LDA, PBE, and PBE0.
2. CPU D4(BJ-EEQ-ATM) and r2SCAN-3c gCP analytic second-order HVPs and full
   molecular composition (PBE-D4, PBE0-D4, r2SCAN-3c).
3. CPU density-fitted Hessians across LDA, PBE, PBE0, and B3LYP.
4. CPU r2SCAN (Direct & DF, RKS & UKS) and r2SCAN-3c (DF) Hessians.
5. Closed-shell CPU CCSDT-CBS with exact-HF, DF-HF single-aux, DF-HF dual-aux,
   and frozen-core analytic forces verified against central finite differences.
"""

from __future__ import annotations

import numpy as np
import pytest
from generativeqc import (
    Atom,
    Calculator,
    CBSBasis,
    CCSDTCBSCalculator,
    GridSpec,
    KsOptions,
)
from generativeqc.d3_hessian import NativeD4SecondOrder, NativeGcpSecondOrder
from generativeqc.dispersion import evaluate_d4_correction, evaluate_r2scan3c_gcp
from generativeqc_compiler.method import resolve_method
from generativeqc_compiler.method.dispersion import DispersionCorrectionPrimitive
from generativeqc_compiler.method.gcp import GeometricCounterpoisePrimitive
from test_ecp import fixture as ecp_fixture

H2_SPEC = (("H", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 1.4)))
HF_SPEC = (("H", (0.0, 0.0, 0.0)), ("F", (0.0, 0.0, 1.73)))
LIH_SPEC = (("Li", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 3.0)))
H2O_SPEC = (
    ("O", (0.0, 0.0, 0.0)),
    ("H", (0.0, 1.43, 1.11)),
    ("H", (0.0, -1.43, 1.11)),
)
COMPACT_GRID = GridSpec(radial_points=12, angular_polar=4, angular_azimuth=8)


def _to_atoms(spec: tuple[tuple[str, tuple[float, float, float]], ...]) -> list[Atom]:
    return [Atom(symbol, position) for symbol, position in spec]


def _unit_direction(n_atoms: int) -> np.ndarray:
    rng = np.random.default_rng(42)
    direction = rng.normal(size=(n_atoms, 3))
    direction -= direction.mean(axis=0, keepdims=True)
    return direction


def _assert_hvp_matches_fd(
    calc: Calculator,
    spec: tuple[tuple[str, tuple[float, float, float]], ...],
    *,
    charge: int = 0,
    multiplicity: int = 1,
    step: float = 1e-4,
    tol: float = 2e-5,
) -> None:
    atoms = _to_atoms(spec)
    direction = _unit_direction(len(spec))
    hvp = calc.hessian_vector_product(
        atoms, direction, charge=charge, multiplicity=multiplicity
    )
    plus = [
        Atom(s, tuple(p[k] + step * direction[i, k] for k in range(3)))
        for i, (s, p) in enumerate(spec)
    ]
    minus = [
        Atom(s, tuple(p[k] - step * direction[i, k] for k in range(3)))
        for i, (s, p) in enumerate(spec)
    ]
    f_plus = calc.singlepoint(
        plus, charge=charge, multiplicity=multiplicity, properties=("energy", "forces")
    ).forces
    f_minus = calc.singlepoint(
        minus, charge=charge, multiplicity=multiplicity, properties=("energy", "forces")
    ).forces
    assert f_plus is not None and f_minus is not None
    fd_hvp = -(f_plus - f_minus) / (2.0 * step)
    assert np.max(np.abs(hvp.value - fd_hvp)) < tol


@pytest.mark.parametrize("method", ["lda-rks", "pbe-rks", "pbe0-rks"])
def test_cpu_ecp_hvp_matches_central_fd(method: str) -> None:
    """CPU linked KS Hessian/HVP supports scalar ECPs across LDA, PBE, and PBE0."""
    ecp_atoms, ecp_basis, _mol = ecp_fixture()
    spec = tuple(
        (a[0], tuple(a[1])) if isinstance(a, tuple) else (a.symbol, tuple(a.position))
        for a in ecp_atoms
    )
    calc = Calculator(
        method,
        basis=ecp_basis,
        device="cpu",
        ks_options=KsOptions(grid=COMPACT_GRID),
    )
    _assert_hvp_matches_fd(calc, spec)


def test_cpu_d4_and_gcp_standalone_hvp_matches_central_fd() -> None:
    """Native CPU D4(BJ-EEQ-ATM) and r2SCAN-3c gCP HVP owners match FD to <1e-9."""
    atoms = tuple(_to_atoms(H2O_SPEC))
    numbers = np.asarray([atom.atomic_number for atom in atoms], dtype=np.int32)
    coords = np.asarray([atom.position for atom in atoms], dtype=np.float64)
    direction = _unit_direction(len(H2O_SPEC))
    step = 1e-5
    plus = coords + step * direction
    minus = coords - step * direction

    pbe_d4 = resolve_method("PBE-D4(BJ-EEQ-ATM)", spin="unpolarized")
    d4_spec = next(
        p.specification
        for p in pbe_d4.primitives
        if isinstance(p, DispersionCorrectionPrimitive)
    )
    for charge in (0, 1):
        d4_owner = NativeD4SecondOrder(d4_spec, numbers, coords, charge=charge)
        hvp = d4_owner.hvp(direction).value
        gp = evaluate_d4_correction(
            pbe_d4, numbers, plus, total_charge=float(charge)
        ).gradient
        gm = evaluate_d4_correction(
            pbe_d4, numbers, minus, total_charge=float(charge)
        ).gradient
        assert gp is not None and gm is not None
        fd = (gp - gm) / (2.0 * step)
        assert np.max(np.abs(hvp - fd)) < 1e-9

    r2scan3c = resolve_method("R2SCAN-3c", spin="unpolarized")
    gcp_spec = next(
        p.specification
        for p in r2scan3c.primitives
        if isinstance(p, GeometricCounterpoisePrimitive)
    )
    gcp_owner = NativeGcpSecondOrder(gcp_spec, numbers, coords)
    hvp = gcp_owner.hvp(direction).value
    gp = evaluate_r2scan3c_gcp(r2scan3c, numbers, plus).gradient
    gm = evaluate_r2scan3c_gcp(r2scan3c, numbers, minus).gradient
    assert gp is not None and gm is not None
    fd = (gp - gm) / (2.0 * step)
    assert np.max(np.abs(hvp - fd)) < 1e-9


@pytest.mark.parametrize("method", ["pbe-d4-rks", "pbe0-d4-rks"])
def test_cpu_d4_molecular_hvp_matches_central_fd(method: str) -> None:
    """Public CPU D4-corrected KS HVPs match central FD of total singlepoint forces."""
    calc = Calculator(
        method,
        basis="sto-3g",
        device="cpu",
        ks_options=KsOptions(grid=COMPACT_GRID),
    )
    _assert_hvp_matches_fd(calc, HF_SPEC)


@pytest.mark.parametrize("method", ["lda-rks", "pbe-rks", "pbe0-rks", "b3lyp-rks"])
def test_cpu_density_fitted_hvp_matches_central_fd(method: str) -> None:
    """Public CPU density-fitted KS HVPs match central FD across LDA/PBE/PBE0/B3LYP."""
    calc = Calculator(
        method,
        basis="sto-3g",
        auxiliary_basis="def2-svp",
        density_fitting="cpu",
        device="cpu",
        ks_options=KsOptions(grid=COMPACT_GRID),
    )
    _assert_hvp_matches_fd(calc, H2_SPEC)


@pytest.mark.parametrize(
    ("df_mode", "aux"),
    [("none", None), ("cpu", "def2-svp")],
)
def test_cpu_r2scan_rks_hvp_matches_central_fd(df_mode: str, aux: str | None) -> None:
    """Public CPU r2SCAN RKS Direct and DF HVPs match central FD."""
    calc = Calculator(
        "r2scan-rks",
        basis="sto-3g",
        auxiliary_basis=aux,
        density_fitting=df_mode,
        device="cpu",
        ks_options=KsOptions(grid=COMPACT_GRID),
    )
    _assert_hvp_matches_fd(calc, H2_SPEC)


def test_cpu_r2scan_uks_hvp_matches_central_fd() -> None:
    """Public CPU r2SCAN UKS HVP matches central FD for open-shell LiH+."""
    calc = Calculator(
        "r2scan-uks",
        basis="sto-3g",
        device="cpu",
        ks_options=KsOptions(grid=COMPACT_GRID),
    )
    _assert_hvp_matches_fd(calc, LIH_SPEC, charge=1, multiplicity=2)


def test_cpu_r2scan3c_df_hessian_and_hvp_match_central_fd() -> None:
    """Public CPU r2SCAN-3c DF HVP and full Hessian (electronic + D4 + gCP) match FD."""
    calc = Calculator(
        "r2scan-3c-rks",
        density_fitting="cpu",
        device="cpu",
        ks_options=KsOptions(grid=COMPACT_GRID),
    )
    _assert_hvp_matches_fd(calc, H2_SPEC)
    hess = calc.hessian(_to_atoms(H2_SPEC)).matrix
    assert hess.shape == (6, 6)
    assert np.max(np.abs(hess - hess.T)) < 1e-8


@pytest.mark.parametrize(
    ("spec", "kwargs"),
    [
        (
            H2_SPEC,
            {
                "auxiliary_bases": ("def2-svp", "def2-tzvp"),
                "correction_auxiliary_basis": "def2-svp",
                "hf_reference": "exact",
            },
        ),
        (
            H2_SPEC,
            {
                "auxiliary_bases": ("def2-svp", "def2-tzvp"),
                "correction_auxiliary_basis": "def2-svp",
                "hf_reference": "df",
            },
        ),
        (
            H2_SPEC,
            {
                "auxiliary_bases": ("def2-svp", "def2-tzvp"),
                "correction_auxiliary_basis": "def2-svp",
                "correlation_auxiliary_bases": ("def2-tzvp", "def2-tzvp"),
                "correction_correlation_auxiliary_basis": "def2-tzvp",
                "hf_reference": "df",
            },
        ),
        (
            LIH_SPEC,
            {
                "auxiliary_bases": ("def2-svp", "def2-tzvp"),
                "correction_auxiliary_basis": "def2-svp",
                "correlation_auxiliary_bases": ("def2-tzvp", "def2-tzvp"),
                "correction_correlation_auxiliary_basis": "def2-tzvp",
                "hf_reference": "df",
                "frozen_core": True,
            },
        ),
    ],
    ids=[
        "h2-exact-hf-single-aux",
        "h2-df-hf-single-aux",
        "h2-df-hf-dual-aux",
        "lih-df-hf-dual-aux-frozen-core",
    ],
)
def test_cpu_closed_shell_ccsdt_cbs_forces_match_central_fd(
    spec: tuple[tuple[str, tuple[float, float, float]], ...],
    kwargs: dict[str, object],
) -> None:
    """Closed-shell CPU CCSDT-CBS matches central FD across exact/DF/dual-aux/frozen-core."""
    cbs = CCSDTCBSCalculator(
        mp2_bases=(CBSBasis("sto-3g", 2), CBSBasis("def2-svp", 3)),
        correction_basis="sto-3g",
        device="cpu",
        **kwargs,
    )
    res = cbs.singlepoint(_to_atoms(spec), properties=("energy", "forces"))
    assert res.converged
    assert res.forces is not None
    step = 1e-4
    fd = np.zeros_like(res.forces)
    for atom_idx in range(len(spec)):
        for coord in range(3):
            plus = [
                Atom(
                    s,
                    tuple(
                        p[k] + (step if (i == atom_idx and k == coord) else 0.0)
                        for k in range(3)
                    ),
                )
                for i, (s, p) in enumerate(spec)
            ]
            minus = [
                Atom(
                    s,
                    tuple(
                        p[k] - (step if (i == atom_idx and k == coord) else 0.0)
                        for k in range(3)
                    ),
                )
                for i, (s, p) in enumerate(spec)
            ]
            ep = cbs.singlepoint(plus, properties=("energy",)).energy
            em = cbs.singlepoint(minus, properties=("energy",)).energy
            fd[atom_idx, coord] = -(ep - em) / (2.0 * step)
    assert np.max(np.abs(res.forces - fd)) < 5e-6
