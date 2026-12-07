"""Unit and derivative parity tests for generic RSH/D4/SRB/mGGA infrastructure."""

from __future__ import annotations

import ctypes
import math
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from generativeqc_compiler.method import (
    MethodSpec,
    compile_ks_execution_plan,
    resolve_method,
)
from generativeqc_compiler.xc.b97m_rsh_basis import (
    B97mRshPolynomialSpec,
    b97m_rsh_basis_provenance,
    build_b97m_rsh_energy_expression,
)
from generativeqc_compiler.xc.spec import POLARIZED

ROOT = Path(__file__).resolve().parents[2]

H2O_BOHR = np.array(
    [
        [0.0, 0.0, 0.2216648744],
        [0.0, 1.4309006215, -0.8866594976],
        [0.0, -1.4309006215, -0.8866594976],
    ],
    dtype=np.float64,
)


class _CSrbScaleTerm(ctypes.Structure):
    _fields_ = [("eta", ctypes.c_double), ("weight", ctypes.c_double)]


class _CSrbOptions(ctypes.Structure):
    _fields_ = [
        ("z_exponent", ctypes.c_double),
        ("r_exponent", ctypes.c_double),
        ("use_def2_ecp_default_cores", ctypes.c_bool),
    ]


@pytest.mark.parametrize(
    ("terms", "z_exp", "r_exp"),
    (
        (((4.0, 0.001),), 1.0, 1.5),
        (((4.0, 0.001),), 1.5, 1.5),
        (((3.0, 0.0005), (5.0, 0.001)), 1.0, 2.0),
    ),
)
def test_srb_pairwise_analytic_gradient_and_hessian_match_finite_difference(
    compiled_probe: Any,
    native_cxx: Any,
    terms: tuple[tuple[float, float], ...],
    z_exp: float,
    r_exp: float,
) -> None:
    """Verify generic pairwise SRB gradient and Hessian against central FD."""

    def build_probe(directory: Path) -> Path:
        source = directory / "srb_pairwise_probe.cpp"
        output = directory / "srb_pairwise_probe.so"
        source.write_text(
            '#include "dft/dispersion/srb_pairwise.hpp"\n'
            'extern "C" int eval_srb_pairwise('
            "std::size_t n, const std::int32_t* z, const double* xyz, "
            "std::size_t n_terms, const generativeqc::dft::dispersion::SrbScaleTerm* terms, "
            "const generativeqc::dft::dispersion::SrbPairwiseOptions* opts, "
            "const std::int32_t* ecp, double* e, double* g, double* h) {\n"
            "  return static_cast<int>(generativeqc::dft::dispersion::evaluate_srb_pairwise("
            "n, z, xyz, n_terms, terms, *opts, e, g, h, ecp));\n"
            "}\n",
            encoding="utf-8",
        )
        native_cxx.build_shared(
            (source,),
            output,
            compile_args=("-std=c++20", "-O2", f"-I{ROOT / 'src'}"),
        )
        return output

    lib = ctypes.CDLL(str(compiled_probe("srb_pairwise_probe", build_probe)))
    eval_fn = lib.eval_srb_pairwise
    eval_fn.argtypes = [
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_size_t,
        ctypes.POINTER(_CSrbScaleTerm),
        ctypes.POINTER(_CSrbOptions),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    eval_fn.restype = ctypes.c_int

    c_terms = (_CSrbScaleTerm * len(terms))(*(_CSrbScaleTerm(e, w) for e, w in terms))
    c_opts = _CSrbOptions(z_exp, r_exp, True)

    def call(
        numbers: list[int], coords: np.ndarray
    ) -> tuple[int, float, np.ndarray, np.ndarray]:
        n = len(numbers)
        z_arr = np.asarray(numbers, dtype=np.int32)
        xyz_arr = np.ascontiguousarray(coords, dtype=np.float64)
        energy = ctypes.c_double(0.0)
        grad = np.zeros(3 * n, dtype=np.float64)
        hess = np.zeros((3 * n, 3 * n), dtype=np.float64)
        rc = eval_fn(
            n,
            z_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            xyz_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            len(terms),
            c_terms,
            ctypes.byref(c_opts),
            None,
            ctypes.byref(energy),
            grad.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            hess.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        return rc, float(energy.value), grad.reshape(n, 3), hess

    rc, e0, g0, h0 = call([8, 1, 1], H2O_BOHR)
    assert rc == 0
    assert e0 < 0.0
    assert np.allclose(h0, h0.T, atol=1e-14)
    assert np.allclose(g0.sum(axis=0), 0.0, atol=1e-14)

    step = 1.0e-5
    g_fd = np.zeros_like(g0)
    h_fd = np.zeros_like(h0)
    for idx in range(H2O_BOHR.size):
        plus = H2O_BOHR.copy().ravel()
        minus = H2O_BOHR.copy().ravel()
        plus[idx] += step
        minus[idx] -= step
        rc_p, e_p, g_p, _ = call([8, 1, 1], plus.reshape(-1, 3))
        rc_m, e_m, g_m, _ = call([8, 1, 1], minus.reshape(-1, 3))
        assert rc_p == 0 and rc_m == 0
        g_fd.ravel()[idx] = (e_p - e_m) / (2.0 * step)
        h_fd[:, idx] = (g_p.ravel() - g_m.ravel()) / (2.0 * step)

    assert float(np.max(np.abs(g0 - g_fd))) < 1.0e-10
    assert float(np.max(np.abs(h0 - h_fd))) < 1.0e-9


def test_srb_pairwise_effective_valence_charge_and_fail_closed_validation(
    compiled_probe: Any, native_cxx: Any
) -> None:
    """Verify def2-ECP valence charge scaling, explicit core override, and domain guards."""

    def build_probe(directory: Path) -> Path:
        source = directory / "srb_pairwise_probe.cpp"
        output = directory / "srb_pairwise_probe.so"
        source.write_text(
            '#include "dft/dispersion/srb_pairwise.hpp"\n'
            'extern "C" int eval_srb_pairwise('
            "std::size_t n, const std::int32_t* z, const double* xyz, "
            "std::size_t n_terms, const generativeqc::dft::dispersion::SrbScaleTerm* terms, "
            "const generativeqc::dft::dispersion::SrbPairwiseOptions* opts, "
            "const std::int32_t* ecp, double* e, double* g, double* h) {\n"
            "  return static_cast<int>(generativeqc::dft::dispersion::evaluate_srb_pairwise("
            "n, z, xyz, n_terms, terms, *opts, e, g, h, ecp));\n"
            "}\n",
            encoding="utf-8",
        )
        native_cxx.build_shared(
            (source,),
            output,
            compile_args=("-std=c++20", "-O2", f"-I{ROOT / 'src'}"),
        )
        return output

    lib = ctypes.CDLL(str(compiled_probe("srb_pairwise_probe", build_probe)))
    eval_fn = lib.eval_srb_pairwise
    eval_fn.argtypes = [
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_size_t,
        ctypes.POINTER(_CSrbScaleTerm),
        ctypes.POINTER(_CSrbOptions),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    eval_fn.restype = ctypes.c_int

    diatomic = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 3.04]], dtype=np.float64)
    toy_terms = (_CSrbScaleTerm * 1)(_CSrbScaleTerm(4.0, 0.001))

    def eval_pair(
        z_list: list[int],
        *,
        z_exp: float = 1.0,
        r_exp: float = 1.5,
        use_def2: bool = True,
        ecp_cores: list[int] | None = None,
        coords: np.ndarray = diatomic,
        terms_arr: Any = toy_terms,
    ) -> tuple[int, float]:
        z_arr = np.asarray(z_list, dtype=np.int32)
        xyz_arr = np.ascontiguousarray(coords, dtype=np.float64)
        ecp_arr = (
            np.asarray(ecp_cores, dtype=np.int32) if ecp_cores is not None else None
        )
        opts = _CSrbOptions(z_exp, r_exp, use_def2)
        energy = ctypes.c_double(0.0)
        rc = eval_fn(
            len(z_list),
            z_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            xyz_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            len(terms_arr),
            terms_arr,
            ctypes.byref(opts),
            (
                ecp_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
                if ecp_arr is not None
                else None
            ),
            ctypes.byref(energy),
            None,
            None,
        )
        return rc, float(energy.value)

    # Default Karlsruhe def2-ECP core for I (Z=53, n_ecp=28 -> Z_eff=25).
    rc_hi, e_hi = eval_pair([53, 1], z_exp=1.0, use_def2=True)
    assert rc_hi == 0
    r0_hi = (1.33 + 0.32) * 1.8897261246257702
    expected_hi = -0.001 * 25.0 * math.exp(-4.0 * (3.04 / r0_hi) ** 1.5)
    assert math.isclose(e_hi, expected_hi, rel_tol=1e-14, abs_tol=1e-15)

    # All-electron mode uses full nuclear charge Z=53.
    rc_ae, e_ae = eval_pair([53, 1], z_exp=1.0, use_def2=False)
    assert rc_ae == 0
    expected_ae = -0.001 * 53.0 * math.exp(-4.0 * (3.04 / r0_hi) ** 1.5)
    assert math.isclose(e_ae, expected_ae, rel_tol=1e-14, abs_tol=1e-15)

    # Explicit per-atom ecp_cores overrides default count.
    rc_override, e_override = eval_pair([57, 1], z_exp=1.0, ecp_cores=[46, 0])
    assert rc_override == 0
    r0_la = (1.80 + 0.32) * 1.8897261246257702
    expected_la = -0.001 * 11.0 * math.exp(-4.0 * (3.04 / r0_la) ** 1.5)
    assert math.isclose(e_override, expected_la, rel_tol=1e-14, abs_tol=1e-15)

    # Fail-closed validation checks.
    assert eval_pair([87, 1])[0] == 2  # unsupported_element (Z > 86)
    assert eval_pair([0, 1])[0] == 2  # unsupported_element (Z < 1)
    assert eval_pair([8, 1], coords=np.zeros((2, 3), dtype=np.float64))[0] == 3
    assert eval_pair([8, 1], r_exp=0.0)[0] == 1  # invalid_argument
    assert eval_pair([8, 1], ecp_cores=[-1, 0])[0] == 1  # invalid_argument
    assert eval_pair([8, 1], ecp_cores=[8, 0])[0] == 1  # Z_eff == 0 invalid
    bad_terms = (_CSrbScaleTerm * 1)(_CSrbScaleTerm(-1.0, 0.001))
    assert eval_pair([8, 1], terms_arr=bad_terms)[0] == 1
    nan_coords = np.array([[0.0, 0.0, math.nan], [0.0, 0.0, 2.0]], dtype=np.float64)
    assert eval_pair([8, 1], coords=nan_coords)[0] == 4  # numerical_failure


def test_b97m_rsh_polynomial_basis_graph_and_derivatives() -> None:
    """Verify generic bounded B97M-RSH Graph construction, spin consistency, and AD."""
    spec = B97mRshPolynomialSpec(
        range_omega=Fraction(3, 10),
        gamma_x=Fraction(1, 250),
        gamma_ss=Fraction(1, 5),
        gamma_os=Fraction(3, 500),
        x_terms=(
            (Fraction(1, 1), 0, 0),
            (Fraction(1, 2), 0, 1),
            (Fraction(-1, 4), 1, 0),
            (Fraction(1, 8), 1, 1),
        ),
        ss_terms=(
            (Fraction(1, 1), 0, 0),
            (Fraction(-1, 2), 1, 0),
            (Fraction(1, 4), 0, 2),
        ),
        os_terms=(
            (Fraction(1, 1), 0, 0),
            (Fraction(1, 3), 0, 1),
            (Fraction(-1, 3), 2, 0),
        ),
    )

    graph_pol, expr_pol, vars_pol = build_b97m_rsh_energy_expression(
        spec, spin="polarized"
    )
    graph_unpol, expr_unpol, vars_unpol = build_b97m_rsh_energy_expression(
        spec, spin="unpolarized"
    )
    assert len(vars_pol) == 7
    assert len(vars_unpol) == 3

    # Equal-spin polarized energy density matches unpolarized energy density.
    rho = 0.24
    sigma = 0.09
    tau = 0.14
    unpol_env = {"rho": rho, "sigma": sigma, "tau": tau}
    pol_env = {
        "rho_a": 0.5 * rho,
        "rho_b": 0.5 * rho,
        "sigma_aa": 0.25 * sigma,
        "sigma_ab": 0.25 * sigma,
        "sigma_bb": 0.25 * sigma,
        "tau_a": 0.5 * tau,
        "tau_b": 0.5 * tau,
    }
    e_unpol = float(graph_unpol.evaluate(expr_unpol, unpol_env))
    e_pol = float(graph_pol.evaluate(expr_pol, pol_env))
    assert math.isfinite(e_unpol) and math.isfinite(e_pol)
    assert math.isclose(e_pol, e_unpol, rel_tol=1e-13, abs_tol=1e-14)

    # Symbolic first derivatives match central finite differences on polarized spin point.
    test_env = {
        "rho_a": 0.17,
        "rho_b": 0.11,
        "sigma_aa": 0.045,
        "sigma_ab": 0.012,
        "sigma_bb": 0.025,
        "tau_a": 0.095,
        "tau_b": 0.062,
    }
    step = 1.0e-6
    for var_name, var in zip(POLARIZED, vars_pol, strict=True):
        d_expr = graph_pol.differentiate(expr_pol, var)
        analytic = float(graph_pol.evaluate(d_expr, test_env))
        plus = dict(test_env)
        minus = dict(test_env)
        plus[var_name] += step
        minus[var_name] -= step
        fd = (
            float(graph_pol.evaluate(expr_pol, plus))
            - float(graph_pol.evaluate(expr_pol, minus))
        ) / (2.0 * step)
        assert abs(analytic - fd) < 1.0e-8, (
            f"AD mismatch for {var_name}: {analytic} vs {fd}"
        )

    # Deterministic provenance and fail-closed spec validation.
    prov_a = b97m_rsh_basis_provenance(spec)
    prov_b = b97m_rsh_basis_provenance(spec)
    assert prov_a == prov_b
    assert prov_a["kind"] == "b97m-rsh-polynomial-basis-v1"

    with pytest.raises(ValueError, match="positive exact Fraction"):
        replace(spec, range_omega=Fraction(0))
    with pytest.raises(TypeError, match="exact Fraction"):
        replace(spec, x_terms=((0.5, 0, 0),))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="nonempty tuple"):
        replace(spec, ss_terms=())


def test_cli_catalog_admits_canonical_rsh_without_nonlocal_on_cuda(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Canonical RSH families without VV10 must use cuda_ks for CUDA catalog admission."""
    from tools import generate_cli_method_catalog as catalog

    rsh_spec = MethodSpec(
        "SYNTH-RSH",
        (("GGA_X_PBE", Fraction(1)), ("GGA_C_PBE", Fraction(1))),
        short_range_exchange=Fraction(1, 5),
        long_range_exchange=Fraction(1, 1),
        range_omega=Fraction(3, 10),
    )
    rsh_ir = resolve_method(rsh_spec, spin="unpolarized")
    rsh_plan = compile_ks_execution_plan(rsh_ir)

    synthetic_record = {
        "name": "SYNTH-RSH",
        "exchange_policy": "canonical",
        "canonical_method": "SYNTH-RSH",
        "scf_domain": "libxc-7.0/work-mgga-v1/smooth-lr-a1.35-order16",
        "cuda_ks": True,
        "cuda_nonlocal_correlation": False,
    }
    monkeypatch.setattr(catalog, "_match_curated", lambda _plan: synthetic_record)
    monkeypatch.setattr(
        catalog,
        "resolve_method",
        lambda name, *, spin: (
            rsh_ir if name == "SYNTH-RSH" else resolve_method(name, spin=spin)
        ),
    )

    cpu, cuda, domain, reason = catalog._admit(rsh_plan)
    assert cpu is True
    assert cuda is True
    assert domain == synthetic_record["scf_domain"]
    assert reason == ""
