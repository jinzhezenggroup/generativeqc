"""B3LYP uses the shared KS execution-plan family, including semantic aliases."""

from dataclasses import replace
from fractions import Fraction

import pytest
from generativeqc.ks import _native_semilocal_code, ks_coefficients
from generativeqc_compiler.method import (
    RangeSeparatedExchangePrimitive,
    compile_ks_execution_plan,
    resolve_method,
)


@pytest.mark.parametrize("spin,exchange", (("unpolarized", -0.1), ("polarized", -0.2)))
def test_b3lyp_family_and_exchange_come_from_the_resolved_graph(
    spin: str, exchange: float
) -> None:
    method = resolve_method("B3LYP", spin=spin)
    alias = replace(method, identifier="review-b3-family-alias")
    for graph in (method, alias):
        assert _native_semilocal_code(graph) == 3
        assert ks_coefficients(graph) == (1.0, 1.0, exchange)
        assert compile_ks_execution_plan(graph).required_lowerers == (
            "semilocal-xc",
            "full-range-exchange",
        )


def test_b3lyp_family_does_not_alias_unqualified_rsh_semilocal() -> None:
    cam = resolve_method("CAM-B3LYP")
    assert _native_semilocal_code(cam) != _native_semilocal_code(
        resolve_method("B3LYP")
    )
    # The qualified host point matches a complete recipe, not any B88/ITYH hybrid.
    drift = replace(
        cam,
        primitives=tuple(
            replace(primitive, coefficient=Fraction(1, 5))
            if isinstance(primitive, RangeSeparatedExchangePrimitive)
            and primitive.operator == "short-range"
            else primitive
            for primitive in cam.primitives
        ),
    )
    with pytest.raises(NotImplementedError, match="qualified lowerer"):
        _native_semilocal_code(drift)
