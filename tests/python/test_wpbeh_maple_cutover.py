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
