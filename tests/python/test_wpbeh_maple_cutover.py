"""Production cutover gates for pinned Libxc WPBEH Maple exchange and HSE06 MethodSpec."""

from __future__ import annotations

import hashlib
import json
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from generativeqc_compiler.common.array_graph import evaluate_array_graph
from generativeqc_compiler.integral.expr import Expr, Graph
from generativeqc_compiler.method.spec import resolve_method
from generativeqc_compiler.xc import wpbeh_maple
from generativeqc_compiler.xc.program import build_program
from generativeqc_compiler.xc.spec import FunctionalSpec
from generativeqc_compiler.xc.wpbeh_maple import wpbeh_exchange, wpbeh_maple_provenance

POLARIZED = ("rho_a", "rho_b", "sigma_aa", "sigma_ab", "sigma_bb", "tau_a", "tau_b")
UNPOLARIZED = ("rho", "sigma", "tau")


def _wpbeh_spec(spin: str, omega: Fraction = Fraction(11, 100)) -> FunctionalSpec:
    return FunctionalSpec(
        "GGA_X_WPBEH_PRODUCTION",
        (("GGA_X_WPBEH", Fraction(1)),),
        spin=spin,
        range_omega=omega,
    )


def _roots(graph: Graph, energy: Expr, variables: tuple[Expr, ...]) -> tuple[Expr, ...]:
    first = tuple(graph.differentiate(energy, variable) for variable in variables)
    second = tuple(
        graph.differentiate(first[i], variables[j])
        for i in range(len(variables))
        for j in range(i, len(variables))
    )
    return (energy, *first, *second)


@pytest.mark.parametrize(
    ("spin", "point"),
    (
        ("unpolarized", np.array((0.40, 0.025, 0.0))),
        ("polarized", np.array((0.25, 0.15, 0.012, 0.004, 0.008, 0.0, 0.0))),
    ),
)
def test_production_wpbeh_matches_dedicated_maple_adapter(
    spin: str, point: np.ndarray
) -> None:
    spec = _wpbeh_spec(spin)
    names = POLARIZED if spin == "polarized" else UNPOLARIZED
    graph = Graph()
    variables = tuple(graph.variable(name) for name in names)
    energy = wpbeh_exchange(graph, spec, variables)
    values = evaluate_array_graph(
        graph, _roots(graph, energy, variables), dict(zip(names, point, strict=True))
    )
    adapter = np.asarray([float(np.asarray(value)) for value in values])
    production = build_program(spec, order=2).evaluate(point[:, None])[:, 0]
    np.testing.assert_allclose(production, adapter, rtol=2e-13, atol=2e-13)


@pytest.mark.parametrize(
    ("rho", "sigma"),
    (
        (0.45, 0.02),  # small-w, small-s
        (0.15, 0.90),  # intermediate ramp s in (1, 15)
        (0.02, 2.50),  # saturated s > 15
        (1.0e-8, 5.0e-22),  # large-w > 14 branch
    ),
)
def test_hse06_method_spec_uses_wpbeh_and_exact_order2_derivatives(
    rho: float, sigma: float
) -> None:
    ir = resolve_method("HSE06", spin="unpolarized")
    sl_prims = [p for p in ir.primitives if hasattr(p, "functional")]
    assert len(sl_prims) == 1
    func = sl_prims[0].functional
    assert dict(func.components) == {
        "GGA_X_WPBEH_0": Fraction(1),
        "GGA_X_WPBEH": Fraction(-1, 4),
        "GGA_C_PBE": Fraction(1),
    }
    assert func.range_omega == Fraction(11, 100)

    prog = build_program(func, order=2)
    pt = np.array([[rho], [sigma], [0.0]])
    vals = prog.evaluate(pt)[:, 0]
    assert np.all(np.isfinite(vals))

    # Compare 1st and 2nd symbolic derivatives against centered finite differences.
    hr = 1.0e-4 * rho
    hs = 1.0e-4 * sigma
    v_rp = prog.evaluate(np.array([[rho + hr], [sigma], [0.0]]))[:, 0]
    v_rm = prog.evaluate(np.array([[rho - hr], [sigma], [0.0]]))[:, 0]
    v_sp = prog.evaluate(np.array([[rho], [sigma + hs], [0.0]]))[:, 0]
    v_sm = prog.evaluate(np.array([[rho], [sigma - hs], [0.0]]))[:, 0]

    np.testing.assert_allclose(
        vals[1], (v_rp[0] - v_rm[0]) / (2.0 * hr), rtol=1e-6, atol=1e-8
    )
    np.testing.assert_allclose(
        vals[2], (v_sp[0] - v_sm[0]) / (2.0 * hs), rtol=1e-6, atol=1e-8
    )
    np.testing.assert_allclose(
        vals[4], (v_rp[1] - v_rm[1]) / (2.0 * hr), rtol=1e-5, atol=1e-7
    )
    np.testing.assert_allclose(
        vals[5], (v_sp[1] - v_sm[1]) / (2.0 * hs), rtol=1e-5, atol=1e-7
    )
    np.testing.assert_allclose(
        vals[7], (v_sp[2] - v_sm[2]) / (2.0 * hs), rtol=1e-5, atol=1e-7
    )


def test_wpbeh_dispatch_calls_maple_adapter(monkeypatch: pytest.MonkeyPatch) -> None:
    called = False

    def replacement(
        graph: Graph,
        spec: FunctionalSpec,
        variables: tuple[Expr, ...],
        *,
        zero_omega: bool = False,
    ) -> Expr:
        nonlocal called
        called = True
        assert not zero_omega
        return graph.constant(0)

    monkeypatch.setattr(wpbeh_maple, "wpbeh_exchange", replacement)
    program = build_program(_wpbeh_spec("unpolarized"), order=0)
    assert called
    np.testing.assert_array_equal(
        program.evaluate(np.array([[0.5], [0.031], [0.0]])), 0.0
    )


def test_wpbeh_identity_records_maple_provenance_and_manifest_pin() -> None:
    spec = _wpbeh_spec("polarized")
    provenance = spec.to_payload()["expression_provenance"]
    direct = wpbeh_maple_provenance(spec.components, spec.range_omega)
    assert direct is not None
    assert provenance["kind"] == "libxc-maple"
    assert set(provenance["components"]) == {"GGA_X_WPBEH"}
    assert (
        provenance["components"]["GGA_X_WPBEH"] == direct["components"]["GGA_X_WPBEH"]
    )

    root = Path(__file__).resolve().parents[2]
    registry = json.loads((root / "upstream/manifest.json").read_text())
    inputs = registry["products"]["libxc-xc-admission"]["canonical_inputs"]
    relative = "python/generativeqc_compiler/xc/wpbeh_maple.py"
    assert (
        inputs[relative] == hashlib.sha256((root / relative).read_bytes()).hexdigest()
    )


def test_wpbeh_and_hse06_match_independent_libxc_oracle_order2() -> None:
    """Verify Maple-lowered WPBEH_0 and HSE06 against pinned independent Libxc 7.0.0 references."""
    # Pinned independent Libxc 7.0.0 references (via pyscf.dft.libxc.eval_xc(..., deriv=2))
    # covering mid-w/small-s, intermediate ramp s in (1, 15), and saturated s > 15.
    pts_unpol = np.array(
        [
            [0.35, 0.02, 0.10],  # rho
            [0.08, 0.05, 5.00],  # sigma
            [0.00, 0.00, 0.00],  # tau
        ],
        dtype=np.float64,
    )
    rho = pts_unpol[0]

    # 1. GGA_X_WPBEH_0 (omega = 0) unpolarized vs Libxc GGA_X_WPBEH (default omega = 0).
    spec0_u = FunctionalSpec(
        "GGA_X_WPBEH_0_ORACLE",
        (("GGA_X_WPBEH_0", Fraction(1)),),
        spin="unpolarized",
        range_omega=Fraction(0),
    )
    v0_u = build_program(spec0_u, order=2).evaluate(pts_unpol)
    ref_wpbeh0_u_exc = np.array(
        [-0.5236444696014875, -0.350525286075403, -0.6079779579822829]
    )
    ref_wpbeh0_u_vrho = np.array(
        [-0.6894689311915738, -0.42149042789424834, -0.7446757216905575]
    )
    ref_wpbeh0_u_vsigma = np.array(
        [-0.014312312017078253, -0.006881493030943335, -0.0004947116671436525]
    )
    ref_wpbeh0_u_v2rho2 = np.array(
        [-0.6940895214116931, -1.931674285732071, -0.007103662821444701]
    )
    ref_wpbeh0_u_v2rs = np.array(
        [0.06144541607923921, -0.763974926875824, -0.01856361557110293]
    )
    ref_wpbeh0_u_v2ss = np.array(
        [-0.01135693564823721, 0.1834111693408099, 0.00018869828349763753]
    )
    np.testing.assert_allclose(v0_u[0] / rho, ref_wpbeh0_u_exc, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(v0_u[1], ref_wpbeh0_u_vrho, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(v0_u[2], ref_wpbeh0_u_vsigma, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(v0_u[4], ref_wpbeh0_u_v2rho2, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(v0_u[5], ref_wpbeh0_u_v2rs, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(v0_u[7], ref_wpbeh0_u_v2ss, rtol=1e-11, atol=1e-11)

    # 2. Full HSE06 semilocal composition (1*GGA_X_WPBEH_0 - 1/4*GGA_X_WPBEH(0.11) + 1*GGA_C_PBE)
    #    unpolarized vs Libxc HYB_GGA_XC_HSE06.
    ir_u = resolve_method("HSE06", spin="unpolarized")
    func_u = next(p for p in ir_u.primitives if hasattr(p, "functional")).functional
    vh_u = build_program(func_u, order=2).evaluate(pts_unpol)
    ref_hse_u_exc = np.array(
        [-0.4667218277527665, -0.2782822971788284, -0.47146411116295006]
    )
    ref_hse_u_vrho = np.array(
        [-0.6070675089049977, -0.3318192643136133, -0.5741387124070059]
    )
    ref_hse_u_vsigma = np.array(
        [0.004159350031386882, -0.005131061637069318, -0.00037018193232344905]
    )
    ref_hse_u_v2rho2 = np.array(
        [-0.52069278981734, -1.521257723747801, -0.012775050278855907]
    )
    ref_hse_u_v2rs = np.array(
        [0.0010329843949744913, -0.5625482769419747, -0.013867929079942104]
    )
    ref_hse_u_v2ss = np.array(
        [-0.029729496749047547, 0.1356410074356458, 0.00014100762404017507]
    )
    np.testing.assert_allclose(vh_u[0] / rho, ref_hse_u_exc, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(vh_u[1], ref_hse_u_vrho, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(vh_u[2], ref_hse_u_vsigma, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(vh_u[4], ref_hse_u_v2rho2, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(vh_u[5], ref_hse_u_v2rs, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(vh_u[7], ref_hse_u_v2ss, rtol=1e-11, atol=1e-11)

    # 3. Spin-polarized WPBEH_0 and HSE06 vs independent Libxc 7.0.0.
    ra = np.array([0.22, 0.015, 0.06])
    rb = np.array([0.13, 0.005, 0.04])
    ga = np.array([0.20, 0.15, 1.5])
    gb = np.array([0.10, 0.05, 0.8])
    pts_pol = np.vstack(
        [ra, rb, ga**2, ga * gb, gb**2, np.zeros_like(ra), np.zeros_like(ra)]
    )
    spec0_p = FunctionalSpec(
        "GGA_X_WPBEH_0_ORACLE",
        (("GGA_X_WPBEH_0", Fraction(1)),),
        spin="polarized",
        range_omega=Fraction(0),
    )
    v0_p = build_program(spec0_p, order=2).evaluate(pts_pol)
    np.testing.assert_allclose(
        v0_p[0] / (ra + rb),
        np.array([-0.5316948807142908, -0.3634445700572612, -0.6142193674891329]),
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        v0_p[1],
        np.array([-0.7436585574645278, -0.4607160830991365, -0.8020766299899547]),
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        v0_p[2],
        np.array([-0.6239598469462483, -0.34260690083456546, -0.6852138016691307]),
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        v0_p[8],
        np.array([-1.1974552815581045, -1.5805207470633231, 0.5496604137147854]),
        rtol=1e-11,
        atol=1e-11,
    )
    np.testing.assert_allclose(
        v0_p[15],
        np.array([-1.7022280331408828, -2.1636785848569513, -0.5409196462142333]),
        rtol=1e-11,
        atol=1e-11,
    )

    ir_p = resolve_method("HSE06", spin="polarized")
    func_p = next(p for p in ir_p.primitives if hasattr(p, "functional")).functional
    vh_p = build_program(func_p, order=2).evaluate(pts_pol)
    np.testing.assert_allclose(
        vh_p[0] / (ra + rb),
        np.array([-0.47097253012638624, -0.2879844584852881, -0.47614232384189104]),
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        vh_p[1],
        np.array([-0.6386222550321825, -0.361287176527069, -0.6171692204402436]),
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        vh_p[2],
        np.array([-0.5701933539324882, -0.27276097069293037, -0.5295247913872684]),
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        vh_p[8],
        np.array([-0.820841102843512, -1.2579533274742152, 0.4067278071236972]),
        rtol=1e-11,
        atol=1e-11,
    )
    np.testing.assert_allclose(
        vh_p[9],
        np.array([-0.11473931525465894, -0.10819735296384517, -0.007068551981788788]),
        rtol=1e-11,
        atol=1e-11,
    )
    np.testing.assert_allclose(
        vh_p[15],
        np.array([-1.0960866910675264, -1.732353202425882, -0.4122876331218174]),
        rtol=1e-11,
        atol=1e-11,
    )

    # 4. emit_native rejects range-separated erfcx/e1_scaled WPBEH ops with an explicit admission error.
    from generativeqc_compiler.xc.contractions import ContractionProgram
    from generativeqc_compiler.xc.native import emit_native

    with pytest.raises(ValueError, match="erfcx|e1_scaled"):
        emit_native(ContractionProgram(_wpbeh_spec("unpolarized"), "energy"))
