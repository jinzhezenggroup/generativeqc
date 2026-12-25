# Copyright (C) 2026 GenerativeQC contributors
# SPDX-License-Identifier: MPL-2.0
"""Stationary second-order (value + f_xc directional action) and fast value lowering for GQC-Rxn-3c.

Shares the exact frozen v1.3 GQC-Rxn-3c rational constants and pinned Libxc 7.0.0
Gill-Toulouse erf / PW92 primitives (``gqc_rxn3c.py``) together with the exact
``libxc-7.0/work-mgga-v1/smooth-lr-a1.35-order16`` floor policy used by SCF and
analytic forces.

Performance design:
1. Spin-additive exchange + parallel correlation (``spin``) is lowered once as a
   3-variable function (rho, sigma, tau) instead of duplicating alpha/beta across
   a monolithic 7-variable DAG.
2. Equal-spin RKS points (alpha == beta, and symmetric RKS directions) take
   dedicated 3-variable opposite-spin sub-kernels (``os_equal``), avoiding all
   spin-polarization zeta stabilization branches.
3. Reduced gradient squared ``x^2 = sigma * rho^(-8/3)`` is formed directly
   without ``sqrt(sigma)^2``, eliminating singular ``sigma^(-1/2)`` derivatives.
4. Half- and third-integer powers are lowered to ``sqrt`` / ``cbrt`` helpers
   instead of general software ``pow()``, giving ~14x faster point evaluation
   with machine-precision (~1e-16) agreement.
"""

from __future__ import annotations

import math
from fractions import Fraction

from generativeqc_compiler.integral.expr import AlgebraForm, Expr, Graph
from generativeqc_compiler.integral.scalar_c import ScalarCEmitter, format_constant

from .gqc_rxn3c import (
    _K_FACTOR_C,
    _ZETA_THRESHOLD,
    DENSITY_THRESHOLD,
    GQC_RXN3C_GAMMA_OS,
    GQC_RXN3C_GAMMA_SS,
    GQC_RXN3C_GAMMA_X,
    GQC_RXN3C_OMEGA,
    GQC_RXN3C_OS_TERMS,
    GQC_RXN3C_SS_TERMS,
    GQC_RXN3C_X_TERMS,
    SIGMA_THRESHOLD,
    TAU_THRESHOLD,
    _poly_wu,
)
from .semilocal_codegen import build_roots
from .spec import FunctionalSpec
from .wb97mv_maple import _stable_pw_stoll_perp, _wb97mv_module

# Physical 10-element feature layout shared by CUDA stationary point consumers:
# (rho_a, rho_b, grad_a[3], grad_b[3], tau_a, tau_b) with tau = 0.5 * sum |grad phi|^2.
_PHYSICAL_FEATURES = (
    "rho_a",
    "rho_b",
    "ax",
    "ay",
    "az",
    "bx",
    "by",
    "bz",
    "tau_a",
    "tau_b",
)

# Distinct compile-time dispatch tag ("RXN3") for cuda_wb97mv_grid.cu.
GQC_RXN3C_STATIONARY_TAG = 0x52584E33

_RS_PREF = (3.0 / (4.0 * math.pi)) ** (1.0 / 3.0)

# Map exact rational fractional exponents (matched within 1e-12) to tiny inline
# sqrt/cbrt helper calls so NVCC/GCC never emit slow general double pow().
_FAST_POWER_HELPERS: tuple[tuple[float, str], ...] = (
    (0.5, "sqrt"),
    (-0.5, "rsqrt"),
    (1.5, "pow_3_2"),
    (-1.5, "pow_m3_2"),
    (1.0 / 3.0, "cbrt"),
    (-1.0 / 3.0, "rcbrt"),
    (2.0 / 3.0, "pow_2_3"),
    (-2.0 / 3.0, "pow_m2_3"),
    (4.0 / 3.0, "pow_4_3"),
    (-4.0 / 3.0, "pow_m4_3"),
    (5.0 / 3.0, "pow_5_3"),
    (-5.0 / 3.0, "pow_m5_3"),
    (-7.0 / 3.0, "pow_m7_3"),
    (-8.0 / 3.0, "pow_m8_3"),
    (-10.0 / 3.0, "pow_m10_3"),
    (-11.0 / 3.0, "pow_m11_3"),
    (-14.0 / 3.0, "pow_m14_3"),
)


def _fast_power_declarations(qualifier: str, prefix: str) -> list[str]:
    """Emit tiny sqrt/cbrt-based power helpers replacing slow double pow()."""
    return [
        f"{qualifier} double {prefix}_sqrt(double x) {{ return sqrt(x); }}",
        f"{qualifier} double {prefix}_rsqrt(double x) {{ return 1.0 / sqrt(x); }}",
        f"{qualifier} double {prefix}_pow_3_2(double x) {{ return x * sqrt(x); }}",
        f"{qualifier} double {prefix}_pow_m3_2(double x) {{ const double r = 1.0 / sqrt(x); return r * r * r; }}",
        f"{qualifier} double {prefix}_cbrt(double x) {{ return cbrt(x); }}",
        f"{qualifier} double {prefix}_rcbrt(double x) {{ return 1.0 / cbrt(x); }}",
        f"{qualifier} double {prefix}_pow_2_3(double x) {{ const double r = cbrt(x); return r * r; }}",
        f"{qualifier} double {prefix}_pow_m2_3(double x) {{ const double r = 1.0 / cbrt(x); return r * r; }}",
        f"{qualifier} double {prefix}_pow_4_3(double x) {{ return x * cbrt(x); }}",
        f"{qualifier} double {prefix}_pow_m4_3(double x) {{ return 1.0 / (x * cbrt(x)); }}",
        f"{qualifier} double {prefix}_pow_5_3(double x) {{ const double r = cbrt(x); return x * r * r; }}",
        f"{qualifier} double {prefix}_pow_m5_3(double x) {{ const double r = 1.0 / cbrt(x); return (r * r) / x; }}",
        f"{qualifier} double {prefix}_pow_m7_3(double x) {{ const double r = 1.0 / cbrt(x); return r / (x * x); }}",
        f"{qualifier} double {prefix}_pow_m8_3(double x) {{ const double r = 1.0 / cbrt(x); return (r * r) / (x * x); }}",
        f"{qualifier} double {prefix}_pow_m10_3(double x) {{ const double r = 1.0 / cbrt(x); const double x3 = x * x * x; return r / x3; }}",
        f"{qualifier} double {prefix}_pow_m11_3(double x) {{ const double r = 1.0 / cbrt(x); const double x3 = x * x * x; return (r * r) / x3; }}",
        f"{qualifier} double {prefix}_pow_m14_3(double x) {{ const double r = 1.0 / cbrt(x); const double x2 = x * x; return (r * r) / (x2 * x2); }}",
    ]


class _FastPowerScalarCEmitter(ScalarCEmitter):
    """ScalarCEmitter lowering exact half/third powers to sqrt/cbrt helpers."""

    def __init__(
        self,
        graph: Graph,
        bindings: dict[str, str],
        *,
        prefix: str,
        coalesce_branches: bool = True,
    ) -> None:
        super().__init__(graph, bindings, coalesce_branches=coalesce_branches)
        self._prefix = prefix

    def _operation_code(self, identifier: int) -> str:
        node = self.graph.nodes[identifier]
        if node.operation == "power":
            payload = node.payload
            if payload is None:
                raise ValueError("power node requires a numeric exponent")
            exponent = float(payload)
            arg = self._reference(node.arguments[0])
            for target, suffix in _FAST_POWER_HELPERS:
                if abs(exponent - target) <= 1.0e-12:
                    return f"{self._prefix}_{suffix}({arg})"
            return (
                f"pow({arg}, {format_constant(exponent, scalar_type=self.scalar_type)})"
            )
        return super()._operation_code(identifier)


def _build_spin_additive_graph() -> tuple[Graph, Expr, tuple[Expr, ...]]:
    """Build single-spin (exchange + parallel correlation) graph in (rho, sigma, tau)."""
    graph = Graph()
    rho = graph.variable("rho")
    sigma = graph.variable("sigma")
    tau = graph.variable("tau")
    module = _wb97mv_module(GQC_RXN3C_OMEGA)
    threshold = graph.constant(Fraction(str(DENSITY_THRESHOLD)))
    k_factor_c = graph.approximate_constant(_K_FACTOR_C)
    rs_pref = graph.approximate_constant(_RS_PREF)

    rs_s = rs_pref * rho.pow(-1.0 / 3.0)
    # Direct x^2 = sigma * rho^(-8/3) without sqrt(sigma)^2 singularity.
    x2 = sigma * rho.pow(-8.0 / 3.0)
    ux = (GQC_RXN3C_GAMMA_X * x2) / (1 + GQC_RXN3C_GAMMA_X * x2)
    uss = (GQC_RXN3C_GAMMA_SS * x2) / (1 + GQC_RXN3C_GAMMA_SS * x2)
    ts = tau * rho.pow(-5.0 / 3.0)
    w = (k_factor_c - ts) / (k_factor_c + ts)

    gx = _poly_wu(graph, w, ux, GQC_RXN3C_X_TERMS)
    gss = _poly_wu(graph, w, uss, GQC_RXN3C_SS_TERMS)
    ex = rho * module.call(graph, "lda_x_erf_spin", rs_s, Fraction(1)) * gx
    epar = rho * module.call(graph, "f_pw", rs_s, Fraction(1)) * gss
    total = graph.select_le(rho, threshold, 0, ex + epar)
    return graph, total, (rho, sigma, tau)


def _build_opposite_spin_graph(
    *, equal_spin: bool
) -> tuple[Graph, Expr, tuple[Expr, ...]]:
    """Build opposite-spin correlation graph (specialized for equal-spin RKS or general UKS)."""
    graph = Graph()
    module = _wb97mv_module(GQC_RXN3C_OMEGA)
    threshold = graph.constant(Fraction(str(DENSITY_THRESHOLD)))
    k_factor_c = graph.approximate_constant(_K_FACTOR_C)
    rs_pref = graph.approximate_constant(_RS_PREF)

    if equal_spin:
        rho_s = graph.variable("rho")
        sigma_s = graph.variable("sigma")
        tau_s = graph.variable("tau")
        density = 2 * rho_s
        rs = rs_pref * density.pow(-1.0 / 3.0)
        rs_s = rs_pref * rho_s.pow(-1.0 / 3.0)
        x2 = sigma_s * rho_s.pow(-8.0 / 3.0)
        u_os = (GQC_RXN3C_GAMMA_OS * x2) / (1 + GQC_RXN3C_GAMMA_OS * x2)
        ts = tau_s * rho_s.pow(-5.0 / 3.0)
        w_os = (k_factor_c - ts) / (k_factor_c + ts)
        gos = _poly_wu(graph, w_os, u_os, GQC_RXN3C_OS_TERMS)
        perp = module.call(graph, "f_pw", rs, Fraction(0)) - module.call(
            graph, "f_pw", rs_s, Fraction(1)
        )
        e_os = graph.select_le(rho_s, threshold, 0, density * perp * gos)
        return graph, e_os, (rho_s, sigma_s, tau_s)

    rho_a = graph.variable("rho_a")
    rho_b = graph.variable("rho_b")
    sigma_aa = graph.variable("sigma_aa")
    sigma_bb = graph.variable("sigma_bb")
    tau_a = graph.variable("tau_a")
    tau_b = graph.variable("tau_b")
    density = rho_a + rho_b
    zeta = (rho_a - rho_b) / density
    rs = rs_pref * density.pow(-1.0 / 3.0)
    rs_a = rs_pref * rho_a.pow(-1.0 / 3.0)
    rs_b = rs_pref * rho_b.pow(-1.0 / 3.0)

    xa2 = sigma_aa * rho_a.pow(-8.0 / 3.0)
    xb2 = sigma_bb * rho_b.pow(-8.0 / 3.0)
    x_os2 = Fraction(1, 2) * (xa2 + xb2)
    u_os = (GQC_RXN3C_GAMMA_OS * x_os2) / (1 + GQC_RXN3C_GAMMA_OS * x_os2)
    ts_a = tau_a * rho_a.pow(-5.0 / 3.0)
    ts_b = tau_b * rho_b.pow(-5.0 / 3.0)
    w_os = (k_factor_c * (ts_a + ts_b) - 2 * ts_a * ts_b) / (
        k_factor_c * (ts_a + ts_b) + 2 * ts_a * ts_b
    )

    f_pw_a = module.call(graph, "f_pw", rs_a, Fraction(1))
    f_pw_b = module.call(graph, "f_pw", rs_b, Fraction(1))
    gos = _poly_wu(graph, w_os, u_os, GQC_RXN3C_OS_TERMS)
    raw_perp = (
        module.call(graph, "f_pw", rs, zeta)
        - (rho_a / density) * f_pw_a
        - (rho_b / density) * f_pw_b
    )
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
    return graph, e_os, (rho_a, rho_b, sigma_aa, sigma_bb, tau_a, tau_b)


def _emit_subkernel(
    name: str,
    graph: Graph,
    energy: Expr,
    variables: tuple[Expr, ...],
    *,
    with_action: bool,
    qualifier: str,
    prefix: str,
) -> str:
    """Differentiate and emit one compact sub-kernel (value or value+action)."""
    n_var = len(variables)
    var_names = [str(graph.nodes[var.identifier].payload) for var in variables]
    potential = tuple(graph.differentiate(energy, var) for var in variables)
    roots: tuple[Expr, ...] = (energy, *potential)
    bindings = {var_name: f"w[{idx}]" for idx, var_name in enumerate(var_names)}

    if with_action:
        seed = graph.variable("dir_seed")
        leaf_directions = {
            var_name: graph.variable(f"dw_{idx}")
            for idx, var_name in enumerate(var_names)
        }
        dv = tuple(
            graph.differentiate(root, seed, leaf_directions) for root in potential
        )
        roots = (*roots, *dv)
        bindings.update({f"dw_{idx}": f"dw[{idx}]" for idx in range(n_var)})

    graph, roots = graph.apply_algebra_form(roots, AlgebraForm.FACTORED_NARY)
    graph, roots = graph.lower_small_integer_powers(roots)
    emitter = _FastPowerScalarCEmitter(
        graph, bindings, prefix=prefix, coalesce_branches=True
    )
    emitter.emit(roots)
    refs = [emitter.reference(root) for root in roots]

    if with_action:
        params = (
            "const double* w, const double* dw, double& energy, double* v, double* dv"
        )
        assigns = [
            f"  energy = {refs[0]};",
            *(f"  v[{idx}] = {refs[1 + idx]};" for idx in range(n_var)),
            *(f"  dv[{idx}] = {refs[1 + n_var + idx]};" for idx in range(n_var)),
        ]
    else:
        params = "const double* w, double& energy, double* v"
        assigns = [
            f"  energy = {refs[0]};",
            *(f"  v[{idx}] = {refs[1 + idx]};" for idx in range(n_var)),
        ]

    return "\n".join(
        [
            f"{qualifier} void {name}({params}) {{",
            *emitter.lines,
            *assigns,
            "}",
        ]
    )


def _canonical_gqc_rxn3c_expression_identity() -> str:
    """Return the exact canonical expression identity matching ``emit_polarized_semilocal``."""
    semilocal = FunctionalSpec(
        identifier="method-ir-semilocal",
        components=(
            ("MGGA_C_GQC_RXN_3C", Fraction(1)),
            ("MGGA_X_GQC_RXN_3C", Fraction(1)),
        ),
        spin="polarized",
        range_omega=Fraction(3, 10),
    )
    outputs = ((), *((idx,) for idx in range(7)))
    _, _, expression_identity = build_roots(semilocal, outputs, production=True)
    return expression_identity


def emit_gqc_rxn3c_fast_polarized(
    *,
    value_type: str,
    function_name: str,
    identity_constant: str,
    function_qualifier: str,
    helper_prefix: str,
    declarations: tuple[str, ...] = (),
    emit_equal_spin_entrypoint: bool = True,
) -> str:
    """Emit fast spin-decomposed zero-``pow()`` GQC-Rxn-3c E/vxc preserving existing ABI.

    Produces the exact same struct layout, function signatures, and canonical
    ``identity_constant`` as ``emit_polarized_semilocal`` while being ~14x faster
    and ~30x smaller in generated C++/CUDA code.
    """
    expression_identity = _canonical_gqc_rxn3c_expression_identity()
    g_spin, e_spin, v_spin = _build_spin_additive_graph()
    g_os, e_os, v_os = _build_opposite_spin_graph(equal_spin=False)
    g_os_eq, e_os_eq, v_os_eq = _build_opposite_spin_graph(equal_spin=True)

    lines: list[str] = [
        f"struct {value_type} {{",
        "  double energy_density;",
        "  double feature_derivative[7];",
        "};",
        f'inline constexpr const char* {identity_constant} = "{expression_identity}";',
        *declarations,
        *_fast_power_declarations(function_qualifier, helper_prefix),
        _emit_subkernel(
            f"{helper_prefix}_spin_value",
            g_spin,
            e_spin,
            v_spin,
            with_action=False,
            qualifier=function_qualifier,
            prefix=helper_prefix,
        ),
        _emit_subkernel(
            f"{helper_prefix}_os_value",
            g_os,
            e_os,
            v_os,
            with_action=False,
            qualifier=function_qualifier,
            prefix=helper_prefix,
        ),
        _emit_subkernel(
            f"{helper_prefix}_os_equal_value",
            g_os_eq,
            e_os_eq,
            v_os_eq,
            with_action=False,
            qualifier=function_qualifier,
            prefix=helper_prefix,
        ),
        f"{function_qualifier} {value_type} {function_name}(",
        "    double rho_a, double rho_b, double sigma_aa, double sigma_ab,",
        "    double sigma_bb, double tau_a, double tau_b) {",
        "  (void)sigma_ab;",
        f"  {value_type} out{{}};",
        "  const double wa[3] = {rho_a, sigma_aa, tau_a};",
        "  const double wb[3] = {rho_b, sigma_bb, tau_b};",
        "  double e_a = 0.0, e_b = 0.0, e_os = 0.0;",
        "  double va[3]{}, vb[3]{};",
        "  if (rho_a == rho_b && sigma_aa == sigma_bb && tau_a == tau_b) {",
        f"    {helper_prefix}_spin_value(wa, e_a, va);",
        "    double vos_eq[3]{};",
        f"    {helper_prefix}_os_equal_value(wa, e_os, vos_eq);",
        "    out.energy_density = 2.0 * e_a + e_os;",
        "    out.feature_derivative[0] = out.feature_derivative[1] = va[0] + 0.5 * vos_eq[0];",
        "    out.feature_derivative[2] = out.feature_derivative[4] = va[1] + 0.5 * vos_eq[1];",
        "    out.feature_derivative[3] = 0.0;",
        "    out.feature_derivative[5] = out.feature_derivative[6] = va[2] + 0.5 * vos_eq[2];",
        "    return out;",
        "  }",
        f"  {helper_prefix}_spin_value(wa, e_a, va);",
        f"  {helper_prefix}_spin_value(wb, e_b, vb);",
        "  const double wos[6] = {rho_a, rho_b, sigma_aa, sigma_bb, tau_a, tau_b};",
        "  double vos[6]{};",
        f"  {helper_prefix}_os_value(wos, e_os, vos);",
        "  out.energy_density = e_a + e_b + e_os;",
        "  out.feature_derivative[0] = va[0] + vos[0];",
        "  out.feature_derivative[1] = vb[0] + vos[1];",
        "  out.feature_derivative[2] = va[1] + vos[2];",
        "  out.feature_derivative[3] = 0.0;",
        "  out.feature_derivative[4] = vb[1] + vos[3];",
        "  out.feature_derivative[5] = va[2] + vos[4];",
        "  out.feature_derivative[6] = vb[2] + vos[5];",
        "  return out;",
        "}",
    ]
    if emit_equal_spin_entrypoint:
        lines.extend(
            [
                f"{function_qualifier} {value_type} {function_name}_equal_spin(",
                "    double rho_a, double rho_b, double sigma_aa, double sigma_ab,",
                "    double sigma_bb, double tau_a, double tau_b) {",
                "  (void)rho_b; (void)sigma_ab; (void)sigma_bb; (void)tau_b;",
                f"  {value_type} out{{}};",
                "  const double wa[3] = {rho_a, sigma_aa, tau_a};",
                "  double e_a = 0.0, e_os = 0.0;",
                "  double va[3]{}, vos_eq[3]{};",
                f"  {helper_prefix}_spin_value(wa, e_a, va);",
                f"  {helper_prefix}_os_equal_value(wa, e_os, vos_eq);",
                "  out.energy_density = 2.0 * e_a + e_os;",
                "  out.feature_derivative[0] = out.feature_derivative[1] = va[0] + 0.5 * vos_eq[0];",
                "  out.feature_derivative[2] = out.feature_derivative[4] = va[1] + 0.5 * vos_eq[1];",
                "  out.feature_derivative[3] = 0.0;",
                "  out.feature_derivative[5] = out.feature_derivative[6] = va[2] + 0.5 * vos_eq[2];",
                "  return out;",
                "}",
            ]
        )
    return "\n".join(lines) + "\n"


def emit_gqc_rxn3c_stationary_header(*, qualifier: str = "__device__ inline") -> str:
    """Emit the complete self-contained GQC-Rxn-3c stationary value + action header."""
    prefix = "gqc_rxn3c_stat"
    lines: list[str] = [
        "// Generated from exact rational GQC-Rxn-3c semilocal Graph.",
        "#pragma once",
        "#include <cmath>",
        "#include <cstdint>",
        "namespace generativeqc::dft::generated {",
        f"inline constexpr std::uint32_t kGqcRxn3cStationaryTag = 0x{GQC_RXN3C_STATIONARY_TAG:x}U;",
        *_fast_power_declarations(qualifier, prefix),
    ]

    for with_action in (False, True):
        mode = "action" if with_action else "value"
        g_spin, e_spin, v_spin = _build_spin_additive_graph()
        lines.append(
            _emit_subkernel(
                f"{prefix}_spin_{mode}",
                g_spin,
                e_spin,
                v_spin,
                with_action=with_action,
                qualifier=qualifier,
                prefix=prefix,
            )
        )
        g_os, e_os, v_os = _build_opposite_spin_graph(equal_spin=False)
        lines.append(
            _emit_subkernel(
                f"{prefix}_os_{mode}",
                g_os,
                e_os,
                v_os,
                with_action=with_action,
                qualifier=qualifier,
                prefix=prefix,
            )
        )
        g_os_eq, e_os_eq, v_os_eq = _build_opposite_spin_graph(equal_spin=True)
        lines.append(
            _emit_subkernel(
                f"{prefix}_os_equal_{mode}",
                g_os_eq,
                e_os_eq,
                v_os_eq,
                with_action=with_action,
                qualifier=qualifier,
                prefix=prefix,
            )
        )

    sigma_floor = float(SIGMA_THRESHOLD * SIGMA_THRESHOLD)
    count = len(_PHYSICAL_FEATURES)

    # Value wrapper (10 physical Cartesian inputs)
    lines.extend(
        [
            f"struct GqcRxn3cStationaryValue {{ double energy; double potential[{count}]; }};",
            f"{qualifier} GqcRxn3cStationaryValue gqc_rxn3c_stationary_value(const double* point) {{",
            "  GqcRxn3cStationaryValue out{};",
            "  const double rho_a = point[0], rho_b = point[1];",
            f"  if (rho_a + rho_b < {DENSITY_THRESHOLD.hex()}) return out;",
            "  const double ax = point[2], ay = point[3], az = point[4];",
            "  const double bx = point[5], by = point[6], bz = point[7];",
            "  const double tau_a = point[8], tau_b = point[9];",
            "  const double sigma_aa = ax * ax + ay * ay + az * az;",
            "  const double sigma_bb = bx * bx + by * by + bz * bz;",
            f"  const double rho_floor = {DENSITY_THRESHOLD.hex()};",
            f"  const double sigma_floor = {sigma_floor.hex()};",
            f"  const double tau_floor = {TAU_THRESHOLD.hex()};",
            "  const double wa[3] = {",
            "      rho_a <= rho_floor ? rho_floor : rho_a,",
            "      sigma_aa <= sigma_floor ? sigma_floor : sigma_aa,",
            "      tau_a <= tau_floor ? tau_floor : tau_a,",
            "  };",
            "  const double wb[3] = {",
            "      rho_b <= rho_floor ? rho_floor : rho_b,",
            "      sigma_bb <= sigma_floor ? sigma_floor : sigma_bb,",
            "      tau_b <= tau_floor ? tau_floor : tau_b,",
            "  };",
            "  double e_a = 0.0, e_b = 0.0, e_os = 0.0;",
            "  double va[3]{}, vb[3]{};",
            "  double v_rho_a = 0.0, v_rho_b = 0.0, v_saa = 0.0, v_sbb = 0.0, v_tau_a = 0.0, v_tau_b = 0.0;",
            "  if (wa[0] == wb[0] && wa[1] == wb[1] && wa[2] == wb[2]) {",
            f"    {prefix}_spin_value(wa, e_a, va);",
            "    double vos_eq[3]{};",
            f"    {prefix}_os_equal_value(wa, e_os, vos_eq);",
            "    out.energy = 2.0 * e_a + e_os;",
            "    v_rho_a = v_rho_b = va[0] + 0.5 * vos_eq[0];",
            "    v_saa = v_sbb = va[1] + 0.5 * vos_eq[1];",
            "    v_tau_a = v_tau_b = va[2] + 0.5 * vos_eq[2];",
            "  } else {",
            f"    {prefix}_spin_value(wa, e_a, va);",
            f"    {prefix}_spin_value(wb, e_b, vb);",
            "    const double wos[6] = {wa[0], wb[0], wa[1], wb[1], wa[2], wb[2]};",
            "    double vos[6]{};",
            f"    {prefix}_os_value(wos, e_os, vos);",
            "    out.energy = e_a + e_b + e_os;",
            "    v_rho_a = va[0] + vos[0];",
            "    v_rho_b = vb[0] + vos[1];",
            "    v_saa = va[1] + vos[2];",
            "    v_sbb = vb[1] + vos[3];",
            "    v_tau_a = va[2] + vos[4];",
            "    v_tau_b = vb[2] + vos[5];",
            "  }",
            "  out.potential[0] = v_rho_a;",
            "  out.potential[1] = v_rho_b;",
            "  out.potential[2] = 2.0 * v_saa * ax;",
            "  out.potential[3] = 2.0 * v_saa * ay;",
            "  out.potential[4] = 2.0 * v_saa * az;",
            "  out.potential[5] = 2.0 * v_sbb * bx;",
            "  out.potential[6] = 2.0 * v_sbb * by;",
            "  out.potential[7] = 2.0 * v_sbb * bz;",
            "  out.potential[8] = v_tau_a;",
            "  out.potential[9] = v_tau_b;",
            "  return out;",
            "}",
        ]
    )

    # Action wrapper (10 physical Cartesian inputs + 10 tangent directions)
    lines.extend(
        [
            f"struct GqcRxn3cStationaryAction {{ double energy; double potential[{count}]; double action[{count}]; }};",
            f"{qualifier} GqcRxn3cStationaryAction gqc_rxn3c_stationary_action(const double* point, const double* direction) {{",
            "  GqcRxn3cStationaryAction out{};",
            "  const double rho_a = point[0], rho_b = point[1];",
            f"  if (rho_a + rho_b < {DENSITY_THRESHOLD.hex()}) return out;",
            "  const double ax = point[2], ay = point[3], az = point[4];",
            "  const double bx = point[5], by = point[6], bz = point[7];",
            "  const double tau_a = point[8], tau_b = point[9];",
            "  const double d_rho_a = direction[0], d_rho_b = direction[1];",
            "  const double d_ax = direction[2], d_ay = direction[3], d_az = direction[4];",
            "  const double d_bx = direction[5], d_by = direction[6], d_bz = direction[7];",
            "  const double d_tau_a = direction[8], d_tau_b = direction[9];",
            "  const double sigma_aa = ax * ax + ay * ay + az * az;",
            "  const double sigma_bb = bx * bx + by * by + bz * bz;",
            "  const double d_sigma_aa = 2.0 * (ax * d_ax + ay * d_ay + az * d_az);",
            "  const double d_sigma_bb = 2.0 * (bx * d_bx + by * d_by + bz * d_bz);",
            f"  const double rho_floor = {DENSITY_THRESHOLD.hex()};",
            f"  const double sigma_floor = {sigma_floor.hex()};",
            f"  const double tau_floor = {TAU_THRESHOLD.hex()};",
            "  const double wa[3] = {",
            "      rho_a <= rho_floor ? rho_floor : rho_a,",
            "      sigma_aa <= sigma_floor ? sigma_floor : sigma_aa,",
            "      tau_a <= tau_floor ? tau_floor : tau_a,",
            "  };",
            "  const double wb[3] = {",
            "      rho_b <= rho_floor ? rho_floor : rho_b,",
            "      sigma_bb <= sigma_floor ? sigma_floor : sigma_bb,",
            "      tau_b <= tau_floor ? tau_floor : tau_b,",
            "  };",
            "  const double dwa[3] = {",
            "      rho_a <= rho_floor ? 0.0 : d_rho_a,",
            "      sigma_aa <= sigma_floor ? 0.0 : d_sigma_aa,",
            "      tau_a <= tau_floor ? 0.0 : d_tau_a,",
            "  };",
            "  const double dwb[3] = {",
            "      rho_b <= rho_floor ? 0.0 : d_rho_b,",
            "      sigma_bb <= sigma_floor ? 0.0 : d_sigma_bb,",
            "      tau_b <= tau_floor ? 0.0 : d_tau_b,",
            "  };",
            "  double e_a = 0.0, e_b = 0.0, e_os = 0.0;",
            "  double va[3]{}, dva[3]{}, vb[3]{}, dvb[3]{};",
            "  double v_rho_a = 0.0, v_rho_b = 0.0, v_saa = 0.0, v_sbb = 0.0, v_tau_a = 0.0, v_tau_b = 0.0;",
            "  double dv_rho_a = 0.0, dv_rho_b = 0.0, dv_saa = 0.0, dv_sbb = 0.0, dv_tau_a = 0.0, dv_tau_b = 0.0;",
            "  if (wa[0] == wb[0] && wa[1] == wb[1] && wa[2] == wb[2] &&",
            "      dwa[0] == dwb[0] && dwa[1] == dwb[1] && dwa[2] == dwb[2]) {",
            f"    {prefix}_spin_action(wa, dwa, e_a, va, dva);",
            "    double vos_eq[3]{}, dvos_eq[3]{};",
            f"    {prefix}_os_equal_action(wa, dwa, e_os, vos_eq, dvos_eq);",
            "    out.energy = 2.0 * e_a + e_os;",
            "    v_rho_a = v_rho_b = va[0] + 0.5 * vos_eq[0];",
            "    v_saa = v_sbb = va[1] + 0.5 * vos_eq[1];",
            "    v_tau_a = v_tau_b = va[2] + 0.5 * vos_eq[2];",
            "    dv_rho_a = dv_rho_b = dva[0] + 0.5 * dvos_eq[0];",
            "    dv_saa = dv_sbb = dva[1] + 0.5 * dvos_eq[1];",
            "    dv_tau_a = dv_tau_b = dva[2] + 0.5 * dvos_eq[2];",
            "  } else {",
            f"    {prefix}_spin_action(wa, dwa, e_a, va, dva);",
            f"    {prefix}_spin_action(wb, dwb, e_b, vb, dvb);",
            "    const double wos[6] = {wa[0], wb[0], wa[1], wb[1], wa[2], wb[2]};",
            "    const double dwos[6] = {dwa[0], dwb[0], dwa[1], dwb[1], dwa[2], dwb[2]};",
            "    double vos[6]{}, dvos[6]{};",
            f"    {prefix}_os_action(wos, dwos, e_os, vos, dvos);",
            "    out.energy = e_a + e_b + e_os;",
            "    v_rho_a = va[0] + vos[0];",
            "    v_rho_b = vb[0] + vos[1];",
            "    v_saa = va[1] + vos[2];",
            "    v_sbb = vb[1] + vos[3];",
            "    v_tau_a = va[2] + vos[4];",
            "    v_tau_b = vb[2] + vos[5];",
            "    dv_rho_a = dva[0] + dvos[0];",
            "    dv_rho_b = dvb[0] + dvos[1];",
            "    dv_saa = dva[1] + dvos[2];",
            "    dv_sbb = dvb[1] + dvos[3];",
            "    dv_tau_a = dva[2] + dvos[4];",
            "    dv_tau_b = dvb[2] + dvos[5];",
            "  }",
            "  out.potential[0] = v_rho_a;",
            "  out.potential[1] = v_rho_b;",
            "  out.potential[2] = 2.0 * v_saa * ax;",
            "  out.potential[3] = 2.0 * v_saa * ay;",
            "  out.potential[4] = 2.0 * v_saa * az;",
            "  out.potential[5] = 2.0 * v_sbb * bx;",
            "  out.potential[6] = 2.0 * v_sbb * by;",
            "  out.potential[7] = 2.0 * v_sbb * bz;",
            "  out.potential[8] = v_tau_a;",
            "  out.potential[9] = v_tau_b;",
            "  out.action[0] = dv_rho_a;",
            "  out.action[1] = dv_rho_b;",
            "  out.action[2] = 2.0 * (dv_saa * ax + v_saa * d_ax);",
            "  out.action[3] = 2.0 * (dv_saa * ay + v_saa * d_ay);",
            "  out.action[4] = 2.0 * (dv_saa * az + v_saa * d_az);",
            "  out.action[5] = 2.0 * (dv_sbb * bx + v_sbb * d_bx);",
            "  out.action[6] = 2.0 * (dv_sbb * by + v_sbb * d_by);",
            "  out.action[7] = 2.0 * (dv_sbb * bz + v_sbb * d_bz);",
            "  out.action[8] = dv_tau_a;",
            "  out.action[9] = dv_tau_b;",
            "  return out;",
            "}",
            "}  // namespace generativeqc::dft::generated",
            "",
        ]
    )
    return "\n".join(lines)
