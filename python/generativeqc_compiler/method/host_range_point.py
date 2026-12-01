"""Select qualified host range and VV10 points by exact KS method recipe."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache

from .ks_execution import KsExecutionPlan, compile_ks_execution_plan
from .spec import SemilocalXCPrimitive, resolve_method

_METHODS = (
    "CAM-B3LYP",
    "CAM-QTP-00",
    "CAM-QTP-01",
    "CAM-QTP-02",
    "CAMH-B3LYP",
    "LC-QTP",
    "MCAM-B3LYP",
    "RCAM-B3LYP",
    "TUNED-CAM-B3LYP",
    "WB97",
    "WB97X",
    "WB97X-V",
    "B97M-V",
    "GAS22",
    "WB97X-D3",
    "WB97X-D",
)
_DIRECT_METHODS = frozenset(
    ("WB97", "WB97X", "WB97X-V", "B97M-V", "GAS22", "WB97X-D", "WB97X-D3")
)


@dataclass(frozen=True)
class RangePoint:
    """An immutable executable electronic graph and its exact Fock recipe."""

    plan: KsExecutionPlan
    code: int

    @property
    def uses_direct_libxc(self) -> bool:
        """Select the qualified one-component Libxc lowering for this recipe."""
        return self.plan.method.identifier in _DIRECT_METHODS


@cache
def points() -> tuple[RangePoint, ...]:
    """Resolve aliases and dispersion independently of the electronic recipe."""
    return tuple(
        RangePoint(
            compile_ks_execution_plan(resolve_method(method, spin="polarized")), code
        )
        for code, method in enumerate(_METHODS, start=0x40000)
    )


def matches(point: RangePoint, plan: KsExecutionPlan) -> bool:
    """Match a complete range graph; never select a point by display name."""
    canonical = point.plan
    requested, catalog = plan.semilocal, canonical.semilocal
    if not isinstance(requested, SemilocalXCPrimitive) or not isinstance(
        catalog, SemilocalXCPrimitive
    ):
        return False
    requested_xc, catalog_xc = requested.functional, catalog.functional
    return (
        requested_xc.components == catalog_xc.components
        and requested_xc.range_omega == catalog_xc.range_omega
        and tuple((t.operator, t.coefficient, t.omega) for t in plan.exchange)
        == tuple((t.operator, t.coefficient, t.omega) for t in canonical.exchange)
        and plan.nonlocal_correlation == canonical.nonlocal_correlation
    )


def find_point(plan: KsExecutionPlan) -> RangePoint | None:
    """Share exact recipe matching between the native catalog and Python SDK."""
    semilocal = plan.semilocal
    if (
        not isinstance(semilocal, SemilocalXCPrimitive)
        or not (semilocal.functional.range_omega or plan.nonlocal_correlation)
        or plan.post_scf
    ):
        return None
    return next((point for point in points() if matches(point, plan)), None)
