"""Select native range and VV10 points by exact KS method recipe."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache

from .ks_execution import KsExecutionPlan, compile_ks_execution_plan
from .spec import LIBXC_METHODS, METHOD_CATALOG, SemilocalXCPrimitive, resolve_method

# Already published IDs are snapshot contracts. New generated recipes use the
# upstream registration ID in a separate code range instead of renumbering them.
_LEGACY_CODES = dict(
    zip(
        (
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
        ),
        range(0x40000, 0x40010),
        strict=True,
    )
)


@dataclass(frozen=True)
class RangePoint:
    """An immutable executable electronic graph and its exact Fock recipe."""

    plan: KsExecutionPlan
    code: int

    @property
    def uses_direct_libxc(self) -> bool:
        """Select direct Libxc lowering for a unit-weight XC registration."""
        semilocal = self.plan.semilocal
        if not isinstance(semilocal, SemilocalXCPrimitive):
            return False
        components = semilocal.functional.components
        return len(components) == 1 and components[0][1] == 1


@cache
def points() -> tuple[RangePoint, ...]:
    """Bind all represented Libxc range/VV10 recipes with native point owners."""
    entries = []
    for name, record in LIBXC_METHODS.items():
        if name not in METHOD_CATALOG or not (
            record["components"] or record.get("direct_semilocal_component")
        ):
            # Split direct-stem recipes such as WB97M-V keep their specialized owner.
            continue
        plan = compile_ks_execution_plan(resolve_method(name, spin="polarized"))
        semilocal = plan.semilocal
        if not isinstance(semilocal, SemilocalXCPrimitive) or not (
            semilocal.functional.range_omega or plan.nonlocal_correlation
        ):
            continue
        # Published points such as WB97X-D3 already have a separate owner
        # for the correction; this point emits only their electronic program.
        if (
            (plan.post_scf and name not in _LEGACY_CODES)
            or any(
                term.operator not in ("short-range", "long-range")
                for term in plan.exchange
            )
            or (
                plan.exchange
                and not any(term.operator == "long-range" for term in plan.exchange)
            )
            or (
                plan.nonlocal_correlation
                and plan.nonlocal_correlation.spec.variant != "vv10"
            )
        ):
            continue
        registration_id = record["libxc_id"]
        if not isinstance(registration_id, int):
            raise TypeError(f"Libxc registration ID for {name} must be an integer")
        code = _LEGACY_CODES.get(name, 0x50000 | registration_id)
        entries.append(RangePoint(plan, code))
    return tuple(sorted(entries, key=lambda item: item.code))


def registration_aliases() -> tuple[tuple[str, str], ...]:
    """Expose literal upstream names without treating the point as semilocal-only."""
    return tuple(
        (str(LIBXC_METHODS[name]["registration"]), name)
        for point in points()
        for name in (point.plan.method.identifier,)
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
