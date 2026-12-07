# Copyright (C) 2026 GenerativeQC contributors
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. See upstream/libxc/7.0.0/COPYING or https://mozilla.org/MPL/2.0/.
"""Generic bounded B97M-style range-separated meta-GGA polynomial Graph builder.

Constructs exact-rational symbolic ``generativeqc_compiler.integral.expr.Graph``
DAGs for range-separated hybrid meta-GGA functionals parameterized by bounded
polynomial expansions in ``w`` (kinetic-energy iso-orbital variable) and ``u``
(reduced-gradient variable), reusing the pinned Libxc 7.0.0 Gill-Toulouse erf
attenuation and Stoll-decomposed modified PW92 correlation primitives.
"""

from __future__ import annotations

import math
import typing
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from generativeqc_compiler.common.provenance import canonical_hash, file_hash
from generativeqc_compiler.integral.expr import Expr, Graph

from . import wb97mv_maple
from .spec import POLARIZED, UNPOLARIZED
from .wb97mv_maple import (
    DENSITY_THRESHOLD,
    SIGMA_THRESHOLD,
    SMOOTH_LR_CUTOFF,
    SMOOTH_LR_ORDER,
    TAU_THRESHOLD,
    _coordinates,
    _stable_pw_stoll_perp,
    _wb97mv_module,
)

PolynomialTerm = tuple[Fraction, int, int]

_ZETA_THRESHOLD = "2.220446049250313e-16"
_K_FACTOR_C = 0.3 * (6.0 * math.pi * math.pi) ** (2.0 / 3.0)


def _validate_terms(name: str, terms: tuple[PolynomialTerm, ...]) -> None:
    if not isinstance(terms, tuple) or not terms:
        raise ValueError(
            f"{name} requires a nonempty tuple of (Fraction, pow_w, pow_u)"
        )
    for coeff, pw, pu in terms:
        if not isinstance(coeff, Fraction):
            raise TypeError(f"{name} coefficients must be exact Fraction values")
        if type(pw) is not int or type(pu) is not int or pw < 0 or pu < 0:
            raise ValueError(f"{name} exponents must be nonnegative integers")


@dataclass(frozen=True)
class B97mRshPolynomialSpec:
    """Exact-rational specification for a bounded B97M-style RSH meta-GGA."""

    range_omega: Fraction
    gamma_x: Fraction
    gamma_ss: Fraction
    gamma_os: Fraction
    x_terms: tuple[PolynomialTerm, ...]
    ss_terms: tuple[PolynomialTerm, ...]
    os_terms: tuple[PolynomialTerm, ...]

    def __post_init__(self) -> None:
        for field_name in ("range_omega", "gamma_x", "gamma_ss", "gamma_os"):
            value = getattr(self, field_name)
            if not isinstance(value, Fraction) or value <= 0:
                raise ValueError(f"{field_name} must be a positive exact Fraction")
        _validate_terms("x_terms", self.x_terms)
        _validate_terms("ss_terms", self.ss_terms)
        _validate_terms("os_terms", self.os_terms)


@dataclass(frozen=True)
class _CoordinateView:
    """Minimal spin/ingredient interface expected by ``wb97mv_maple._coordinates``."""

    spin: str
    ingredients: tuple[str, ...] = ("rho", "sigma", "tau")


def _poly_wu(
    graph: Graph,
    w: Expr,
    u: Expr,
    terms: tuple[PolynomialTerm, ...],
) -> Expr:
    """Evaluate sum_k c_k * w^(pw_k) * u^(pu_k) with exact rational coefficients."""
    pieces: list[Expr] = []
    for coeff, pw, pu in terms:
        term: Expr = graph.constant(coeff)
        if pw == 1:
            term = term * w
        elif pw > 1:
            term = term * w.pow(pw)
        if pu == 1:
            term = term * u
        elif pu > 1:
            term = term * u.pow(pu)
        pieces.append(term)
    return graph.sum(pieces)


def build_b97m_rsh_energy_expression(
    spec: B97mRshPolynomialSpec,
    *,
    spin: str = "polarized",
    exchange_weight: Fraction = Fraction(1),
    correlation_weight: Fraction = Fraction(1),
) -> tuple[Graph, Expr, tuple[Expr, ...]]:
    """Build a symbolic B97M-style RSH meta-GGA energy-density DAG.

    Returns ``(graph, energy_density, variables)`` in GenerativeQC's standard
    polarized or unpolarized feature layout.
    """
    if not isinstance(spec, B97mRshPolynomialSpec):
        raise TypeError("spec must be a B97mRshPolynomialSpec")
    if spin not in ("polarized", "unpolarized"):
        raise ValueError("spin must be 'polarized' or 'unpolarized'")
    if not isinstance(exchange_weight, Fraction) or not isinstance(
        correlation_weight, Fraction
    ):
        raise TypeError("exchange_weight and correlation_weight must be exact Fraction")
    if not exchange_weight and not correlation_weight:
        raise ValueError(
            "at least one of exchange_weight or correlation_weight must be nonzero"
        )

    features = POLARIZED if spin == "polarized" else UNPOLARIZED
    graph = Graph()
    variables = tuple(graph.variable(name) for name in features)
    density, zeta, rs, xs_a, xs_b, ts_a, ts_b = _coordinates(
        graph, _CoordinateView(spin=spin), variables
    )
    if spin == "polarized":
        rho_a, rho_b = variables[:2]
    else:
        rho_a = rho_b = density / 2

    module = _wb97mv_module(spec.range_omega)
    threshold = graph.constant(Fraction(str(DENSITY_THRESHOLD)))
    k_factor_c = graph.approximate_constant(_K_FACTOR_C)

    # Bounded reduced-gradient (u) and iso-orbital kinetic-energy (w) variables.
    xa2 = xs_a * xs_a
    xb2 = xs_b * xs_b
    ux_a = (spec.gamma_x * xa2) / (1 + spec.gamma_x * xa2)
    ux_b = (spec.gamma_x * xb2) / (1 + spec.gamma_x * xb2)
    uss_a = (spec.gamma_ss * xa2) / (1 + spec.gamma_ss * xa2)
    uss_b = (spec.gamma_ss * xb2) / (1 + spec.gamma_ss * xb2)
    x_os2 = Fraction(1, 2) * (xa2 + xb2)
    u_os = (spec.gamma_os * x_os2) / (1 + spec.gamma_os * x_os2)

    w_a = (k_factor_c - ts_a) / (k_factor_c + ts_a)
    w_b = (k_factor_c - ts_b) / (k_factor_c + ts_b)
    w_os = (k_factor_c * (ts_a + ts_b) - 2 * ts_a * ts_b) / (
        k_factor_c * (ts_a + ts_b) + 2 * ts_a * ts_b
    )

    # Spin-resolved Wigner-Seitz radii: rs_s = (3 / (4 * pi * rho_s))^(1/3).
    rs_pref = graph.approximate_constant((3.0 / (4.0 * math.pi)) ** (1.0 / 3.0))
    rs_a = rs_pref * rho_a.pow(-1.0 / 3.0)
    rs_b = rs_pref * rho_b.pow(-1.0 / 3.0)

    pieces: list[Expr] = []
    if exchange_weight:
        gx_a = _poly_wu(graph, w_a, ux_a, spec.x_terms)
        gx_b = _poly_wu(graph, w_b, ux_b, spec.x_terms)
        ex_a = rho_a * module.call(graph, "lda_x_erf_spin", rs_a, Fraction(1)) * gx_a
        ex_b = rho_b * module.call(graph, "lda_x_erf_spin", rs_b, Fraction(1)) * gx_b
        if spin == "polarized":
            ex_a = graph.select_le(rho_a, threshold, 0, ex_a)
            ex_b = graph.select_le(rho_b, threshold, 0, ex_b)
        pieces.append(exchange_weight * (ex_a + ex_b))

    if correlation_weight:
        gss_a = _poly_wu(graph, w_a, uss_a, spec.ss_terms)
        gss_b = _poly_wu(graph, w_b, uss_b, spec.ss_terms)
        f_pw_a = module.call(graph, "f_pw", rs_a, Fraction(1))
        f_pw_b = module.call(graph, "f_pw", rs_b, Fraction(1))
        epar_a = rho_a * f_pw_a * gss_a
        epar_b = rho_b * f_pw_b * gss_b
        if spin == "polarized":
            epar_a = graph.select_le(rho_a, threshold, 0, epar_a)
            epar_b = graph.select_le(rho_b, threshold, 0, epar_b)

        gos = _poly_wu(graph, w_os, u_os, spec.os_terms)
        raw_perp = (
            module.call(graph, "f_pw", rs, zeta)
            - (rho_a / density) * f_pw_a
            - (rho_b / density) * f_pw_b
        )
        if spin == "polarized":
            alpha_major = _stable_pw_stoll_perp(graph, module, rs, rho_a, rho_b)
            beta_major = _stable_pw_stoll_perp(graph, module, rs, rho_b, rho_a)
            zeta_floor = graph.constant(Fraction(_ZETA_THRESHOLD))
            alpha_major = graph.select_le(1 - zeta, zeta_floor, raw_perp, alpha_major)
            beta_major = graph.select_le(1 + zeta, zeta_floor, raw_perp, beta_major)
            perp = graph.select_le(
                1000 * rho_b,
                rho_a,
                alpha_major,
                graph.select_le(1000 * rho_a, rho_b, beta_major, raw_perp),
            )
            e_os = graph.select_le(
                rho_a,
                threshold,
                0,
                graph.select_le(rho_b, threshold, 0, density * perp * gos),
            )
        else:
            e_os = density * raw_perp * gos
        pieces.append(correlation_weight * (epar_a + epar_b + e_os))

    return graph, graph.sum(pieces), variables


def b97m_rsh_basis_provenance(spec: B97mRshPolynomialSpec) -> dict[str, typing.Any]:
    """Return deterministic exact-rational provenance for a B97M-style RSH spec."""
    if not isinstance(spec, B97mRshPolynomialSpec):
        raise TypeError("spec must be a B97mRshPolynomialSpec")
    module = _wb97mv_module(spec.range_omega)
    return {
        "kind": "b97m-rsh-polynomial-basis-v1",
        "builder_sha256": file_hash(Path(__file__)),
        "wb97mv_adapter_sha256": file_hash(Path(wb97mv_maple.__file__)),
        "libxc_maple_sha256": module.transitive_sha256,
        "parameters_sha256": canonical_hash(
            {
                "range_omega": str(spec.range_omega),
                "gamma_x": str(spec.gamma_x),
                "gamma_ss": str(spec.gamma_ss),
                "gamma_os": str(spec.gamma_os),
                "x_terms": [[str(c), pw, pu] for c, pw, pu in spec.x_terms],
                "ss_terms": [[str(c), pw, pu] for c, pw, pu in spec.ss_terms],
                "os_terms": [[str(c), pw, pu] for c, pw, pu in spec.os_terms],
            }
        ),
        "runtime_policy": {
            "density_threshold": DENSITY_THRESHOLD,
            "sigma_threshold": SIGMA_THRESHOLD,
            "tau_threshold": TAU_THRESHOLD,
            "smooth_lr_cutoff": SMOOTH_LR_CUTOFF,
            "smooth_lr_order": SMOOTH_LR_ORDER,
        },
    }
