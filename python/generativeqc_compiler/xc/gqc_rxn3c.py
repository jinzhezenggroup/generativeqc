# Copyright (C) 2026 GenerativeQC contributors
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. See upstream/libxc/7.0.0/COPYING or https://mozilla.org/MPL/2.0/.
"""GQC-Rxn-3c bounded meta-GGA (i + j <= 2) range-separated hybrid XC lowering.

Lowers the exact-rational bounded B97M-RSH polynomial expansion directly into
``generativeqc_compiler.integral.expr.Graph``, reusing the pinned Libxc 7.0.0
Gill-Toulouse erf attenuation and Stoll-decomposed modified PW92 correlation
primitives so CPU and CUDA AOT point kernels share one symbolic source of truth.

The composite method combines:
- Range-separated Hartree-Fock exchange (omega = 3/10, c_x_sr = 1/10, c_x_lr = 1);
- Bounded meta-GGA semilocal XC (i + j <= 2 in w and u);
- DFT-D4(BJ-EEQ-ATM) dispersion (s6 = 1, s8 = 837/902, s9 = 1, a1 = 9/20, a2 = 9/2);
- Effective-valence-charge single-scale short-range basis correction (1-SRB,
  eta = 9/2, s = 306/75727, z_exp = 1) for elements H-Rn (Z = 1..86).

Intended orbital basis: minimally augmented polarized double-zeta basis
(ma-def2-svp-pol: Karlsruhe def2-SVP on H and Truhlar ma-def2-SVP on heavy
atoms) paired with Karlsruhe def2-ECP for Z >= 37.
"""

from __future__ import annotations

import math
import typing
from fractions import Fraction
from pathlib import Path

from generativeqc_compiler.common.provenance import canonical_hash, file_hash
from generativeqc_compiler.integral.expr import Expr, Graph

from . import wb97mv_maple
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

GQC_RXN3C_COMPONENTS = ("MGGA_X_GQC_RXN_3C", "MGGA_C_GQC_RXN_3C")
GQC_RXN3C_OMEGA = Fraction(3, 10)
GQC_RXN3C_SHORT_EXCHANGE = Fraction(1, 10)
GQC_RXN3C_LONG_EXCHANGE = Fraction(1, 1)

# Exact rational bounded meta-GGA (i + j <= 2) parameters:
# tuples of (exact Fraction coefficient, pow_w, pow_u).
GQC_RXN3C_GAMMA_X = Fraction(1, 250)  # 0.004
GQC_RXN3C_GAMMA_SS = Fraction(1, 5)  # 0.2
GQC_RXN3C_GAMMA_OS = Fraction(3, 500)  # 0.006

GQC_RXN3C_X_TERMS: tuple[tuple[Fraction, int, int], ...] = (
    (Fraction(9, 10), 0, 0),
    (Fraction(237, 383), 0, 1),
    (Fraction(-91, 732), 1, 0),
    (Fraction(-5, 219), 1, 1),
    (Fraction(15, 47), 2, 0),
    (Fraction(179, 61), 0, 2),
)
GQC_RXN3C_SS_TERMS: tuple[tuple[Fraction, int, int], ...] = (
    (Fraction(1913, 902), 0, 0),
    (Fraction(1583, 810), 0, 1),
    (Fraction(-5593, 946), 1, 0),
    (Fraction(-107, 34), 2, 0),
    (Fraction(-1133, 558), 0, 2),
)
GQC_RXN3C_OS_TERMS: tuple[tuple[Fraction, int, int], ...] = (
    (Fraction(536, 445), 0, 0),
    (Fraction(-1506, 853), 0, 1),
    (Fraction(1382, 413), 1, 0),
    (Fraction(860, 677), 2, 0),
    (Fraction(137, 115), 0, 2),
)

# Exact rational D4(BJ-EEQ-ATM) and single-scale effective-valence-charge 1-SRB parameters.
GQC_RXN3C_D4_PARAMS = {
    "s6": Fraction(1, 1),
    "s8": Fraction(837, 902),
    "s9": Fraction(1, 1),
    "a1": Fraction(9, 20),
    "a2": Fraction(9, 2),
}
GQC_RXN3C_SRB_Z_EXP = Fraction(1, 1)
GQC_RXN3C_SRB_TERMS: tuple[tuple[Fraction, Fraction], ...] = (
    (Fraction(9, 2), Fraction(306, 75727)),
)
GQC_RXN3C_SUPPORTED_ELEMENTS: tuple[int, ...] = tuple(range(1, 87))

_ZETA_THRESHOLD = "2.220446049250313e-16"
_K_FACTOR_C = 0.3 * (6.0 * math.pi * math.pi) ** (2.0 / 3.0)


def _poly_wu(
    graph: Graph,
    w: Expr,
    u: Expr,
    terms: tuple[tuple[Fraction, int, int], ...],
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


def energy_expression(spec: typing.Any) -> tuple[Graph, Expr, tuple[Expr, ...]]:
    """Build the exact GQC-Rxn-3c semilocal XC DAG for CPU and CUDA AOT lowering."""
    active = {name for name, coefficient in spec.components if coefficient}
    if not active or not active <= set(GQC_RXN3C_COMPONENTS):
        raise ValueError("GQC-Rxn-3c expression received unsupported components")
    if "MGGA_X_GQC_RXN_3C" in active and spec.range_omega <= 0:
        raise ValueError("GQC-Rxn-3c exchange requires positive range_omega")

    graph = Graph()
    variables = tuple(graph.variable(name) for name in spec.features)
    density, zeta, rs, xs_a, xs_b, ts_a, ts_b = _coordinates(graph, spec, variables)
    if spec.spin == "polarized":
        rho_a, rho_b = variables[:2]
    else:
        rho_a = rho_b = density / 2

    module = _wb97mv_module(spec.range_omega)
    threshold = graph.constant(Fraction(str(DENSITY_THRESHOLD)))
    k_factor_c = graph.approximate_constant(_K_FACTOR_C)

    # Reduced gradient and iso-orbital kinetic-energy enhancement variables.
    xa2 = xs_a * xs_a
    xb2 = xs_b * xs_b
    ux_a = (GQC_RXN3C_GAMMA_X * xa2) / (1 + GQC_RXN3C_GAMMA_X * xa2)
    ux_b = (GQC_RXN3C_GAMMA_X * xb2) / (1 + GQC_RXN3C_GAMMA_X * xb2)
    uss_a = (GQC_RXN3C_GAMMA_SS * xa2) / (1 + GQC_RXN3C_GAMMA_SS * xa2)
    uss_b = (GQC_RXN3C_GAMMA_SS * xb2) / (1 + GQC_RXN3C_GAMMA_SS * xb2)
    x_os2 = Fraction(1, 2) * (xa2 + xb2)
    u_os = (GQC_RXN3C_GAMMA_OS * x_os2) / (1 + GQC_RXN3C_GAMMA_OS * x_os2)

    w_a = (k_factor_c - ts_a) / (k_factor_c + ts_a)
    w_b = (k_factor_c - ts_b) / (k_factor_c + ts_b)
    w_os = (k_factor_c * (ts_a + ts_b) - 2 * ts_a * ts_b) / (
        k_factor_c * (ts_a + ts_b) + 2 * ts_a * ts_b
    )

    # Spin-resolved Wigner-Seitz radii: rs_s = (3 / (4 * pi * rho_s))^(1/3).
    rs_pref = graph.approximate_constant((3.0 / (4.0 * math.pi)) ** (1.0 / 3.0))
    rs_a = rs_pref * rho_a.pow(-1.0 / 3.0)
    rs_b = rs_pref * rho_b.pow(-1.0 / 3.0)

    def _build_exchange() -> Expr:
        # lda_x_erf_spin(rs_s, 1) returns epsilon_x^{SR} for fully polarized density rho_s,
        # so spin energy density is rho_s * lda_x_erf_spin(rs_s, 1) * g_x(w_s, u_s).
        gx_a = _poly_wu(graph, w_a, ux_a, GQC_RXN3C_X_TERMS)
        gx_b = _poly_wu(graph, w_b, ux_b, GQC_RXN3C_X_TERMS)
        ex_a = rho_a * module.call(graph, "lda_x_erf_spin", rs_a, Fraction(1)) * gx_a
        ex_b = rho_b * module.call(graph, "lda_x_erf_spin", rs_b, Fraction(1)) * gx_b
        if spec.spin == "polarized":
            ex_a = graph.select_le(rho_a, threshold, 0, ex_a)
            ex_b = graph.select_le(rho_b, threshold, 0, ex_b)
        return ex_a + ex_b

    def _build_correlation() -> Expr:
        # Parallel correlation: rho_s * f_pw(rs_s, 1) * g_ss(w_s, u_ss_s).
        gss_a = _poly_wu(graph, w_a, uss_a, GQC_RXN3C_SS_TERMS)
        gss_b = _poly_wu(graph, w_b, uss_b, GQC_RXN3C_SS_TERMS)
        f_pw_a = module.call(graph, "f_pw", rs_a, Fraction(1))
        f_pw_b = module.call(graph, "f_pw", rs_b, Fraction(1))
        epar_a = rho_a * f_pw_a * gss_a
        epar_b = rho_b * f_pw_b * gss_b
        if spec.spin == "polarized":
            epar_a = graph.select_le(rho_a, threshold, 0, epar_a)
            epar_b = graph.select_le(rho_b, threshold, 0, epar_b)

        # Antiparallel correlation with pure-spin stabilization near |zeta| -> 1.
        gos = _poly_wu(graph, w_os, u_os, GQC_RXN3C_OS_TERMS)
        raw_perp = (
            module.call(graph, "f_pw", rs, zeta)
            - (rho_a / density) * f_pw_a
            - (rho_b / density) * f_pw_b
        )
        if spec.spin == "polarized":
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
        return epar_a + epar_b + e_os

    builders = {
        "MGGA_X_GQC_RXN_3C": _build_exchange,
        "MGGA_C_GQC_RXN_3C": _build_correlation,
    }
    total = graph.sum(
        coefficient * builders[name]()
        for name, coefficient in spec.components
        if coefficient
    )
    return graph, total, variables


def gqc_rxn3c_provenance(
    components: tuple[tuple[str, typing.Any], ...],
    range_omega: typing.Any,
) -> dict[str, typing.Any] | None:
    """Return deterministic exact-rational provenance for GQC-Rxn-3c semilocal XC."""
    active = {name for name, coefficient in components if coefficient}
    if not (active & set(GQC_RXN3C_COMPONENTS)):
        return None
    module = _wb97mv_module(range_omega)
    return {
        "kind": "gqc-rxn-3c-rational-b97m-rsh",
        "adapter_sha256": file_hash(Path(__file__)),
        "wb97mv_adapter_sha256": file_hash(Path(wb97mv_maple.__file__)),
        "libxc_maple_sha256": module.transitive_sha256,
        "parameters_sha256": canonical_hash(
            {
                "omega": str(GQC_RXN3C_OMEGA),
                "c_x_sr": str(GQC_RXN3C_SHORT_EXCHANGE),
                "c_x_lr": str(GQC_RXN3C_LONG_EXCHANGE),
                "c_x": [[str(c), pw, pu] for c, pw, pu in GQC_RXN3C_X_TERMS],
                "c_ss": [[str(c), pw, pu] for c, pw, pu in GQC_RXN3C_SS_TERMS],
                "c_os": [[str(c), pw, pu] for c, pw, pu in GQC_RXN3C_OS_TERMS],
                "d4": {k: str(v) for k, v in GQC_RXN3C_D4_PARAMS.items()},
                "srb_z_exp": str(GQC_RXN3C_SRB_Z_EXP),
                "srb": [[str(eta), str(w)] for eta, w in GQC_RXN3C_SRB_TERMS],
            }
        ),
        "runtime_policy": {
            "density_threshold": DENSITY_THRESHOLD,
            "sigma_threshold": SIGMA_THRESHOLD,
            "tau_threshold": TAU_THRESHOLD,
            "smooth_lr_cutoff": SMOOTH_LR_CUTOFF,
            "smooth_lr_order": SMOOTH_LR_ORDER,
        },
        "components": sorted(active & set(GQC_RXN3C_COMPONENTS)),
    }
