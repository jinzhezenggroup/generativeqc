"""Canonical DFT method composition IR and audited named manifests (#396).

This module is intentionally representation-only.  It resolves method names or
explicit :class:`MethodSpec` declarations into a backend-neutral graph of typed
primitives.  Runtime/provider capability remains a separate concern: representing
PBE0 here does not make hybrid KS execution available automatically.
"""

from __future__ import annotations

import typing
from dataclasses import dataclass, replace
from fractions import Fraction
from types import MappingProxyType
from typing import ClassVar

from generativeqc_compiler.common.exact import require_fraction
from generativeqc_compiler.common.provenance import canonical_hash
from generativeqc_compiler.xc._generated_libxc_methods import (
    LIBXC_METHODS,
)
from generativeqc_compiler.xc._generated_libxc_methods import (
    METHOD_METADATA_SEMANTICS as LIBXC_METHOD_METADATA_SEMANTICS,
)
from generativeqc_compiler.xc._generated_split_hybrids import SPLIT_HYBRIDS
from generativeqc_compiler.xc.gqc_rxn3c import (
    GQC_RXN3C_COMPONENTS,
    GQC_RXN3C_SUPPORTED_ELEMENTS,
)
from generativeqc_compiler.xc.spec import COMPONENTS, FunctionalSpec
from generativeqc_compiler.xc.spec import VERSION as XC_VERSION
from generativeqc_compiler.xc.user_expression import UserExpression

from .basis_binding import (
    BasisBinding,
    gqc_rxn3c_ma_def2_svp_pol,
    r2scan3c_def2_mtzvpp_h_ar,
)
from .dispersion import (
    D4_METHOD_SUFFIX,
    ChgSpec,
    D3Spec,
    D4Spec,
    DispersionCorrectionPrimitive,
    b3lyp_d3_bj_spec,
    d3_bj_spec_for_method,
    d4_eeq_spec_for_method,
    gqc_rxn3c_d4_eeq,
    pbe0_d3_bj_spec,
    pbe0_d3_zero_spec,
    pbe_d3_bj_atm_spec,
    pbe_d3_bj_spec,
    pbe_d3_zero_spec,
    pbe_d4_eeq_spec,
    r2scan3c_d4_eeq,
    wb97x_d3_zero_spec,
)
from .gcp import GCPSpec, GeometricCounterpoisePrimitive, r2scan3c_gcp
from .nonlocal_correlation import (
    R2SCAN_RVV10,
    NonlocalCorrelationPrimitive,
    NonlocalCorrelationSpec,
)
from .pt2 import PT2CorrelationPrimitive, PT2CorrelationSpec

METHOD_IR_VERSION = "dft-method-ir-v1"
METHOD_CATALOG_VERSION = "dft-method-catalog-v1"
FULL_RANGE = "full-range"
SHORT_RANGE = "short-range"
LONG_RANGE = "long-range"
_RANGE_OPERATORS = (SHORT_RANGE, LONG_RANGE)
_SPINS = ("polarized", "unpolarized")
_INGREDIENT_ORDER = ("rho", "sigma", "tau")


class UnsupportedMethod(ValueError):
    """The requested method composition cannot be represented by this IR."""


def _canonical_components(components: typing.Any) -> typing.Any:
    totals = {}
    for name, coefficient in components:
        totals[name] = totals.get(name, Fraction(0)) + coefficient
    return tuple(
        (name, coefficient)
        for name, coefficient in sorted(totals.items())
        if coefficient
    )


@dataclass(frozen=True)
class MethodSpec:
    """Declarative method composition before canonical primitive resolution.

    ``semilocal_components`` uses the audited scalar-XC component IDs owned by
    :mod:`generativeqc_compiler.xc`.  Duplicate component entries are legal here so a
    caller can compose fragments; resolution combines them exactly and removes
    cancellations before constructing ``MethodIR``.
    """

    identifier: str
    semilocal_components: tuple[tuple[str, Fraction], ...]
    exact_exchange: Fraction = Fraction(0)
    short_range_exchange: Fraction = Fraction(0)
    long_range_exchange: Fraction = Fraction(0)
    range_omega: Fraction = Fraction(0)
    version: str = METHOD_CATALOG_VERSION
    dispersion: D3Spec | D4Spec | ChgSpec | None = None
    nonlocal_correlation: NonlocalCorrelationSpec | None = None
    basis: BasisBinding | None = None
    gcp: GCPSpec | None = None
    pt2_correlation: PT2CorrelationSpec | None = None

    def __post_init__(self) -> None:
        """Validate immutable exact-rational composition and correction bindings.

        Raise UnsupportedMethod for invalid components, version or composition,
        and TypeError for incorrectly typed correction or basis records.
        Validation establishes representability, not backend executability."""
        if not isinstance(self.identifier, str) or not self.identifier.strip():
            raise UnsupportedMethod("method requires a non-empty identifier")
        if self.version != METHOD_CATALOG_VERSION:
            raise UnsupportedMethod("unsupported method manifest version")
        if not isinstance(self.semilocal_components, tuple):
            raise UnsupportedMethod("semilocal components must be an immutable tuple")
        for item in self.semilocal_components:
            if not isinstance(item, tuple) or len(item) != 2:
                raise UnsupportedMethod(
                    "semilocal components require immutable (ID, Fraction) pairs"
                )
            name, coefficient = item
            if name not in COMPONENTS:
                raise UnsupportedMethod(f"unsupported semilocal component {name!r}")
            require_fraction(
                coefficient,
                f"component {name}",
                UnsupportedMethod,
                role="coefficient",
            )
            if not coefficient:
                raise UnsupportedMethod("zero-valued manifest components are ambiguous")
        if self.nonlocal_correlation is not None and not isinstance(
            self.nonlocal_correlation, NonlocalCorrelationSpec
        ):
            raise TypeError("nonlocal correlation requires NonlocalCorrelationSpec")
        if self.dispersion is not None and not isinstance(
            self.dispersion, (D3Spec, D4Spec, ChgSpec)
        ):
            raise TypeError("dispersion requires a D3Spec, D4Spec or ChgSpec")
        if self.basis is not None and not isinstance(self.basis, BasisBinding):
            raise TypeError("basis requires BasisBinding")
        if self.gcp is not None and not isinstance(self.gcp, GCPSpec):
            raise TypeError("gCP requires GCPSpec")
        if self.pt2_correlation is not None and not isinstance(
            self.pt2_correlation, PT2CorrelationSpec
        ):
            raise TypeError("PT2 correlation requires PT2CorrelationSpec")
        if self.gcp is not None and self.basis is None:
            raise UnsupportedMethod("gCP requires an explicit basis binding")
        if (
            self.gcp is not None
            and self.basis is not None
            and self.gcp.basis != self.basis.name
        ):
            raise UnsupportedMethod("gCP basis does not match the method basis binding")
        for label, value in (
            ("exact exchange", self.exact_exchange),
            ("short-range exchange", self.short_range_exchange),
            ("long-range exchange", self.long_range_exchange),
            ("range omega", self.range_omega),
        ):
            require_fraction(value, label, UnsupportedMethod, role="coefficient")
            if value < 0:
                raise UnsupportedMethod(f"{label} must be nonnegative")
        has_range_exchange = bool(self.short_range_exchange or self.long_range_exchange)
        has_range_semilocal = any(
            name in ("GGA_X_ITYH", "MGGA_X_WB97M_V", "MGGA_X_GQC_RXN_3C")
            and coefficient
            for name, coefficient in self.semilocal_components
        )
        if bool(self.range_omega) != (has_range_exchange or has_range_semilocal):
            raise UnsupportedMethod(
                "range-separated composition requires one positive range_omega, "
                "which is otherwise forbidden"
            )
        if not (
            self.semilocal_components
            or self.exact_exchange
            or has_range_exchange
            or self.nonlocal_correlation
        ):
            raise UnsupportedMethod("method composition cannot be empty")

    def to_payload(self) -> typing.Any:
        """Return a fresh manifest payload with exact rational coefficients."""
        return {
            "identifier": self.identifier,
            "version": self.version,
            "semilocal_components": [
                [name, str(coefficient)]
                for name, coefficient in self.semilocal_components
            ],
            "exact_exchange": str(self.exact_exchange),
            **(
                {"nonlocal_correlation": self.nonlocal_correlation.to_payload()}
                if self.nonlocal_correlation
                else {}
            ),
            "short_range_exchange": str(self.short_range_exchange),
            "long_range_exchange": str(self.long_range_exchange),
            "range_omega": str(self.range_omega),
            **({"dispersion": self.dispersion.to_payload()} if self.dispersion else {}),
            **({"basis": self.basis.to_payload()} if self.basis else {}),
            **({"gcp": self.gcp.to_payload()} if self.gcp else {}),
            **(
                {"pt2_correlation": self.pt2_correlation.to_payload()}
                if self.pt2_correlation
                else {}
            ),
        }


@dataclass(frozen=True)
class SemilocalXCPrimitive:
    """One canonical semilocal-XC node backed by the #161 expression compiler.

    Direct construction normalizes component order and removes inactive terms,
    just like ``resolve_method``, while retaining the functional's provenance.
    """

    functional: FunctionalSpec
    kind: ClassVar[str] = "semilocal_xc"

    def __post_init__(self) -> None:
        if not isinstance(self.functional, FunctionalSpec):
            raise TypeError("semilocal primitive requires FunctionalSpec")
        if any(
            (
                self.functional.exact_exchange,
                self.functional.long_range_exchange,
            )
        ):
            raise UnsupportedMethod(
                "semilocal primitive cannot hide exact-exchange operators"
            )
        # FunctionalSpec intentionally preserves its declaration order. Normalize
        # at this boundary so catalog specs and explicit MethodIR construction
        # share a semantic identity without mutating the caller's XC declaration.
        components = _canonical_components(self.functional.components)
        if components != self.functional.components:
            object.__setattr__(
                self, "functional", replace(self.functional, components=components)
            )

    @property
    def derivative_capabilities(self) -> typing.Any:
        return ("energy-density", "feature-gradient", "feature-hessian")

    def semantic_payload(self) -> typing.Any:
        functional = self.functional.to_payload()
        # The functional identifier is descriptive.  MethodIR semantic identity is
        # determined by audited expressions, coefficients, spin and provenance.
        functional.pop("identifier", None)
        return {
            "kind": self.kind,
            "functional": functional,
            "derivative_capabilities": self.derivative_capabilities,
        }

    def to_payload(self) -> typing.Any:
        return {
            **self.semantic_payload(),
            "functional_identifier": self.functional.identifier,
        }


@dataclass(frozen=True, slots=True)
class UserExpressionXCPrimitive:
    """Original user XC mathematics; never inherits audited XC components."""

    expression: UserExpression
    kind: ClassVar[str] = "user_expression_xc"
    derivative_capabilities: ClassVar[tuple[str, ...]] = (
        "energy-density",
        "feature-gradient",
    )

    def __post_init__(self) -> None:
        if type(self.expression) is not UserExpression:
            raise TypeError("user XC primitive requires UserExpression")

    def semantic_payload(self) -> dict:
        return {
            "kind": self.kind,
            "expression_identity": self.expression.identity,
            "derivative_capabilities": self.derivative_capabilities,
        }

    def to_payload(self) -> dict:
        return {**self.semantic_payload(), "expression": self.expression.to_payload()}


@dataclass(frozen=True)
class RangeSeparatedExchangePrimitive:
    """Explicit SR/LR exact exchange with one immutable inverse-Bohr omega."""

    coefficient: Fraction
    omega: Fraction
    operator: str
    kind: ClassVar[str] = "range_separated_exchange"

    def __post_init__(self) -> None:
        require_fraction(
            self.coefficient,
            "range-separated exchange",
            UnsupportedMethod,
            role="coefficient",
        )
        require_fraction(
            self.omega,
            "range omega",
            UnsupportedMethod,
            role="coefficient",
        )
        if self.coefficient <= 0 or self.omega <= 0:
            raise UnsupportedMethod(
                "range-separated exchange requires positive coefficient and omega"
            )
        if self.operator not in _RANGE_OPERATORS:
            raise UnsupportedMethod(
                f"unsupported range-separated operator {self.operator!r}"
            )

    @property
    def derivative_capabilities(self) -> typing.Any:
        # #249 supplies first nuclear derivatives for both range operators.
        # Complete molecular forces still require a stationary mean-field owner.
        return ("energy", "fock", "nuclear-gradient")

    def semantic_payload(self) -> typing.Any:
        return {
            "kind": self.kind,
            "operator": self.operator,
            "coefficient": str(self.coefficient),
            "omega": str(self.omega),
            "omega_units": "bohr^-1",
            "derivative_capabilities": self.derivative_capabilities,
        }

    def to_payload(self) -> typing.Any:
        return self.semantic_payload()


@dataclass(frozen=True)
class ExactExchangePrimitive:
    """Structural exact-exchange node; provider selection stays runtime-owned."""

    coefficient: Fraction
    operator: str = FULL_RANGE
    kind: ClassVar[str] = "exact_exchange"

    def __post_init__(self) -> None:
        require_fraction(
            self.coefficient,
            "exact exchange",
            UnsupportedMethod,
            role="coefficient",
        )
        if self.coefficient <= 0:
            raise UnsupportedMethod(
                "exact-exchange primitive requires a positive weight"
            )
        if self.operator != FULL_RANGE:
            raise UnsupportedMethod(
                "only full-range exact exchange is representable in the first MethodIR slice"
            )

    @property
    def derivative_capabilities(self) -> typing.Any:
        # The common full-range ERI first-derivative provider is consumed by the
        # stationary CPU diagnostic. This does not grant public/CUDA forces.
        return ("energy", "fock", "eri-first-derivative")

    def fock_coefficient(self, spin: typing.Any) -> typing.Any:
        """K coefficient for occupation-weighted restricted or spin densities."""
        if spin not in _SPINS:
            raise UnsupportedMethod("unsupported exchange density spin convention")
        return -self.coefficient / (2 if spin == "unpolarized" else 1)

    def semantic_payload(self) -> typing.Any:
        return {
            "kind": self.kind,
            "operator": self.operator,
            "coefficient": str(self.coefficient),
            "derivative_capabilities": self.derivative_capabilities,
        }

    def to_payload(self) -> typing.Any:
        return self.semantic_payload()


MethodPrimitive = (
    SemilocalXCPrimitive
    | UserExpressionXCPrimitive
    | ExactExchangePrimitive
    | NonlocalCorrelationPrimitive
    | RangeSeparatedExchangePrimitive
    | DispersionCorrectionPrimitive
    | GeometricCounterpoisePrimitive
    | PT2CorrelationPrimitive
)


@dataclass(frozen=True)
class MethodIR:
    """Canonical, backend-neutral DFT method graph.

    ``identity`` hashes semantic composition and provenance but intentionally not
    the descriptive manifest name.  ``manifest_identity`` includes that name for
    result provenance, so aliases can remain auditable without fragmenting caches
    for mathematically identical graphs.
    """

    identifier: str
    spin: str
    primitives: tuple[MethodPrimitive, ...]
    basis: BasisBinding | None = None
    version: str = METHOD_IR_VERSION

    def __post_init__(self) -> None:
        """Validate canonical primitive order, spin and explicit basis bindings.

        Raise UnsupportedMethod for noncanonical or incompatible composition,
        and TypeError for an invalid basis record. Named R2SCAN-3c composition
        must retain its defining components; backend admission is separate."""
        if not isinstance(self.identifier, str) or not self.identifier.strip():
            raise UnsupportedMethod("MethodIR requires a non-empty identifier")
        if self.spin not in _SPINS:
            raise UnsupportedMethod(f"unsupported spin mode {self.spin!r}")
        if self.version != METHOD_IR_VERSION:
            raise UnsupportedMethod("unsupported MethodIR version")
        if not isinstance(self.primitives, tuple) or not self.primitives:
            raise UnsupportedMethod("MethodIR requires at least one primitive")
        allowed = (
            SemilocalXCPrimitive,
            UserExpressionXCPrimitive,
            ExactExchangePrimitive,
            NonlocalCorrelationPrimitive,
            RangeSeparatedExchangePrimitive,
            DispersionCorrectionPrimitive,
            GeometricCounterpoisePrimitive,
            PT2CorrelationPrimitive,
        )
        if not all(isinstance(primitive, allowed) for primitive in self.primitives):
            raise UnsupportedMethod("MethodIR contains an unsupported primitive")

        def primitive_order(primitive: MethodPrimitive) -> int:
            if isinstance(primitive, (SemilocalXCPrimitive, UserExpressionXCPrimitive)):
                return 0
            if isinstance(primitive, ExactExchangePrimitive):
                return 1
            if isinstance(primitive, RangeSeparatedExchangePrimitive):
                return 2 if primitive.operator == SHORT_RANGE else 3
            if isinstance(primitive, NonlocalCorrelationPrimitive):
                return 4
            if isinstance(primitive, DispersionCorrectionPrimitive):
                return 5
            if isinstance(primitive, GeometricCounterpoisePrimitive):
                return 6
            return 7

        keys = [primitive_order(primitive) for primitive in self.primitives]
        if keys != sorted(keys) or len(keys) != len(set(keys)):
            raise UnsupportedMethod(
                "MethodIR primitives must be canonical and unique by operator family"
            )
        semilocal = [
            primitive
            for primitive in self.primitives
            if isinstance(primitive, SemilocalXCPrimitive)
        ]
        if semilocal and semilocal[0].functional.spin != self.spin:
            raise UnsupportedMethod("semilocal primitive spin does not match MethodIR")
        if any(isinstance(p, UserExpressionXCPrimitive) for p in self.primitives) and (
            len(self.primitives) != 1 or self.basis is not None
        ):
            raise UnsupportedMethod(
                "user XC MethodIR currently requires a standalone expression"
            )
        if self.basis is not None and not isinstance(self.basis, BasisBinding):
            raise TypeError("MethodIR basis requires BasisBinding")
        gcp = [
            p for p in self.primitives if isinstance(p, GeometricCounterpoisePrimitive)
        ]
        if gcp:
            if self.basis is None:
                raise UnsupportedMethod(
                    "gCP primitive requires a MethodIR basis binding"
                )
            if gcp[0].specification.basis != self.basis.name:
                raise UnsupportedMethod(
                    "gCP primitive basis does not match MethodIR basis"
                )
        if self.identifier in ("R2SCAN-3c", "GQC-RXN-3C"):
            canonical = METHOD_CATALOG[self.identifier]
            if self.basis != canonical.basis or self.primitives != _method_primitives(
                canonical, self.spin
            ):
                raise UnsupportedMethod(
                    f"{self.identifier} is a canonical manifest; changed defining "
                    "components require a different explicit identifier"
                )

    @property
    def reference(self) -> typing.Any:
        """Return unrestricted for polarized spin, otherwise restricted."""
        return "unrestricted" if self.spin == "polarized" else "restricted"

    @property
    def full_range_exact_exchange(self) -> Fraction:
        """Return the canonical full-range exact-exchange fraction.

        Range-separated exchange remains structurally separate and is not folded
        into this value.  This lets downstream SCF composition consume the same
        coefficient that defines MethodIR without method-name dispatch.
        """
        for primitive in self.primitives:
            if isinstance(primitive, ExactExchangePrimitive):
                return primitive.coefficient
        return Fraction(0)

    def preflight_atomic_numbers(self, atomic_numbers: typing.Any) -> typing.Any:
        """Reject unsupported chemistry before lowering or correction execution."""

        values = tuple(atomic_numbers)
        if any(type(z) is not int or not 1 <= z <= 118 for z in values):
            raise UnsupportedMethod("atomic numbers must be integers in [1, 118]")
        if self.basis is not None:
            try:
                self.basis.require_atomic_numbers(values)
            except (TypeError, ValueError) as error:
                raise UnsupportedMethod(str(error)) from error
        for primitive in self.primitives:
            if isinstance(primitive, SemilocalXCPrimitive) and any(
                name in GQC_RXN3C_COMPONENTS and coeff
                for name, coeff in primitive.functional.components
            ):
                unsupported = tuple(
                    sorted(set(values) - set(GQC_RXN3C_SUPPORTED_ELEMENTS))
                )
                if unsupported:
                    raise UnsupportedMethod(
                        f"GQC-Rxn-3c supports only the 72 Karlsruhe def2 elements "
                        f"H-La (Z=1..57) and Hf-Rn (Z=72..86); 4f lanthanides "
                        f"Ce-Lu (Z=58..71) and atomic numbers {unsupported} are not supported"
                    )
            if isinstance(primitive, GeometricCounterpoisePrimitive):
                unsupported = tuple(
                    sorted(
                        set(values)
                        - set(primitive.specification.supported_atomic_numbers)
                    )
                )
                if unsupported:
                    raise UnsupportedMethod(
                        f"gCP does not support atomic numbers {unsupported} "
                        "in this canonical method domain"
                    )
        return values

    @property
    def requirements(self) -> typing.Any:
        """Return fresh ordered ingredient/operator requirements for admission.

        This is a mathematical dependency description, not a support claim
        for any runtime backend. An explicit basis contributes its payload."""
        ingredients = set()
        operators = []
        for primitive in self.primitives:
            if isinstance(primitive, SemilocalXCPrimitive):
                ingredients.update(primitive.functional.ingredients)
                operators.append("semilocal-xc")
            elif isinstance(primitive, UserExpressionXCPrimitive):
                ingredients.update(primitive.expression.ingredients)
                operators.append("user-expression-xc")
            elif isinstance(
                primitive, (ExactExchangePrimitive, RangeSeparatedExchangePrimitive)
            ):
                operators.append(primitive.operator + "-exchange")
            elif isinstance(primitive, NonlocalCorrelationPrimitive):
                ingredients.update(primitive.required_ingredients)
                operators.append("nonlocal-correlation")
            elif isinstance(primitive, DispersionCorrectionPrimitive):
                if isinstance(primitive.specification, D3Spec):
                    if primitive.specification.damping == "zero":
                        operators.append("geometry-d3-zero")
                    elif primitive.specification.s9:
                        operators.append("geometry-d3-bj-atm")
                    else:
                        operators.append("geometry-d3-bj")
                elif isinstance(primitive.specification, D4Spec):
                    operators.append("geometry-d4-bj-eeq")
                else:
                    operators.append("geometry-chg-wb97x-d")
            elif isinstance(primitive, GeometricCounterpoisePrimitive):
                operators.append("geometry-gcp")
            else:
                operators.append("pt2-correlation")
        result = {
            "spin": self.spin,
            "reference": self.reference,
            "ingredients": tuple(
                name for name in _INGREDIENT_ORDER if name in ingredients
            ),
            "operators": tuple(operators),
        }
        if self.basis is not None:
            result["basis"] = self.basis.to_payload()
        return result

    def semantic_payload(self) -> typing.Any:
        """Return canonical mathematical content, excluding the manifest name."""
        return {
            "version": self.version,
            "spin": self.spin,
            "reference": self.reference,
            "basis": self.basis.semantic_payload() if self.basis else None,
            "primitives": [
                primitive.semantic_payload() for primitive in self.primitives
            ],
        }

    def to_payload(self) -> typing.Any:
        """Return a fresh provenance payload including identifier and requirements."""
        return {
            "identifier": self.identifier,
            **self.semantic_payload(),
            "requirements": self.requirements,
            "primitives": [primitive.to_payload() for primitive in self.primitives],
        }

    @property
    def identity(self) -> typing.Any:
        """Hash mathematical content independently of descriptive manifest aliases."""
        return canonical_hash(self.semantic_payload())

    @property
    def manifest_identity(self) -> typing.Any:
        """Hash the full provenance payload including the descriptive identifier."""
        return canonical_hash(self.to_payload())


def _generated_fraction(value: object, field: str) -> Fraction:
    if not isinstance(value, str):
        raise UnsupportedMethod(f"generated Libxc {field} must be an exact string")
    try:
        return Fraction(value)
    except (ValueError, ZeroDivisionError) as error:
        raise UnsupportedMethod(
            f"generated Libxc {field} is not an exact fraction"
        ) from error


def _generated_components(
    record: typing.Mapping[str, object],
) -> tuple[tuple[str, Fraction], ...]:
    raw = record["components"]
    if not isinstance(raw, (list, tuple)):
        raise UnsupportedMethod("generated Libxc components must be a sequence")
    result: list[tuple[str, Fraction]] = []
    for item in raw:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise UnsupportedMethod(
                "generated Libxc component must be a name/coefficient pair"
            )
        name, coefficient = item
        if not isinstance(name, str):
            raise UnsupportedMethod("generated Libxc component name must be a string")
        result.append((name, _generated_fraction(coefficient, "component coefficient")))
    return tuple(result)


def _generated_libxc_method_specs() -> dict[str, MethodSpec]:
    """Materialize representable pinned-Libxc hybrids as backend-neutral specs.

    This is representation admission only. Native/public capability remains owned
    by execution-plan and Calculator qualification gates. Unsupported component
    families stay in the generated metadata inventory without entering MethodIR.
    """
    result: dict[str, MethodSpec] = {}
    for identifier, record in LIBXC_METHODS.items():
        semantics = record["metadata_semantics"]
        if (
            not isinstance(semantics, str)
            or semantics != LIBXC_METHOD_METADATA_SEMANTICS
        ):
            raise UnsupportedMethod(
                "generated Libxc method metadata needs regeneration"
            )
        components = _generated_components(record)
        direct_component = record.get("direct_semilocal_component")
        direct_stem = record["direct_semilocal_stem"]
        if direct_component is not None:
            if not isinstance(direct_component, str):
                raise UnsupportedMethod(
                    "generated Libxc direct component must be a name"
                )
            components = ((direct_component, Fraction(1)),)
        elif direct_stem is not None:
            if not isinstance(direct_stem, str):
                raise UnsupportedMethod(
                    "generated Libxc direct semilocal stem must be a string"
                )
            family_value = record["family"]
            if not isinstance(family_value, str):
                raise UnsupportedMethod("generated Libxc family must be a string")
            family = {"hyb_gga": "GGA", "hyb_mgga": "MGGA"}.get(family_value)
            if family is None:
                continue
            components = (
                (f"{family}_X_{direct_stem}", Fraction(1)),
                (f"{family}_C_{direct_stem}", Fraction(1)),
            )
        if not components or any(name not in COMPONENTS for name, _ in components):
            continue
        nonlocal_correlation = None
        variant = record["nonlocal_variant"]
        if variant is not None:
            if not isinstance(variant, str):
                raise UnsupportedMethod(
                    "generated Libxc nonlocal variant must be a string"
                )
            b, c = record["nlc_b"], record["nlc_c"]
            if variant != "vv10" or b is None or c is None:
                continue
            nonlocal_correlation = NonlocalCorrelationSpec(
                variant,
                _generated_fraction(b, "VV10 b"),
                _generated_fraction(c, "VV10 c"),
            )
        dispersion = None
        if identifier == "WB97X-D":
            dispersion = ChgSpec()
        elif identifier == "WB97X-D3":
            dispersion = wb97x_d3_zero_spec()
        result[identifier] = MethodSpec(
            identifier,
            components,
            exact_exchange=_generated_fraction(
                record["exact_exchange"], "exact exchange"
            ),
            short_range_exchange=_generated_fraction(
                record["short_range_exchange"], "short-range exchange"
            ),
            long_range_exchange=_generated_fraction(
                record["long_range_exchange"], "long-range exchange"
            ),
            range_omega=_generated_fraction(record["range_omega"], "range omega"),
            dispersion=dispersion,
            nonlocal_correlation=nonlocal_correlation,
        )
    return result


_GENERATED_LIBXC_METHOD_SPECS = MappingProxyType(_generated_libxc_method_specs())


def _generated_split_hybrid_method_specs() -> dict[str, MethodSpec]:
    result: dict[str, MethodSpec] = {}
    for identifier, record in SPLIT_HYBRIDS.items():
        components = tuple(
            (
                name,
                _generated_fraction(coefficient, "split-hybrid component coefficient"),
            )
            for name, coefficient in record["components"]
        )
        if any(name not in COMPONENTS for name, _ in components):
            raise UnsupportedMethod(
                f"generated split-hybrid components are unavailable for {identifier}"
            )
        result[identifier] = MethodSpec(
            identifier,
            components,
            exact_exchange=_generated_fraction(
                record["exact_exchange"], "split-hybrid exact exchange"
            ),
        )
    return result


_GENERATED_SPLIT_HYBRID_METHOD_SPECS = MappingProxyType(
    _generated_split_hybrid_method_specs()
)


METHOD_CATALOG = MappingProxyType(
    {
        "LDA_XC_PW": MethodSpec(
            "LDA_XC_PW",
            (("LDA_X", Fraction(1)), ("LDA_C_PW", Fraction(1))),
        ),
        "PBE": MethodSpec(
            "PBE",
            (("GGA_X_PBE", Fraction(1)), ("GGA_C_PBE", Fraction(1))),
        ),
        "SCAN": MethodSpec(
            "SCAN",
            (("MGGA_X_SCAN", Fraction(1)), ("MGGA_C_SCAN", Fraction(1))),
        ),
        "SCAN0": MethodSpec(
            "SCAN0",
            (("MGGA_X_SCAN", Fraction(3, 4)), ("MGGA_C_SCAN", Fraction(1))),
            exact_exchange=Fraction(1, 4),
        ),
        "PW91": MethodSpec(
            "PW91",
            (("GGA_X_PW91", Fraction(1)), ("GGA_C_PW91", Fraction(1))),
        ),
        "R2SCAN": MethodSpec(
            "R2SCAN",
            (("MGGA_X_R2SCAN", Fraction(1)), ("MGGA_C_R2SCAN", Fraction(1))),
        ),
        "R2SCAN+RVV10": MethodSpec(
            "R2SCAN+RVV10",
            (("MGGA_X_R2SCAN", Fraction(1)), ("MGGA_C_R2SCAN", Fraction(1))),
            nonlocal_correlation=R2SCAN_RVV10,
        ),
        "RSCAN": MethodSpec(
            "RSCAN",
            (("MGGA_X_RSCAN", Fraction(1)), ("MGGA_C_RSCAN", Fraction(1))),
        ),
        "RSCAN0": MethodSpec(
            "RSCAN0",
            (("MGGA_X_RSCAN", Fraction(3, 4)), ("MGGA_C_RSCAN", Fraction(1))),
            exact_exchange=Fraction(1, 4),
        ),
        "R2SCANH": MethodSpec(
            "R2SCANH",
            (("MGGA_X_R2SCAN", Fraction(9, 10)), ("MGGA_C_R2SCAN", Fraction(1))),
            exact_exchange=Fraction(1, 10),
        ),
        "R2SCAN0": MethodSpec(
            "R2SCAN0",
            (("MGGA_X_R2SCAN", Fraction(3, 4)), ("MGGA_C_R2SCAN", Fraction(1))),
            exact_exchange=Fraction(1, 4),
        ),
        "R2SCAN50": MethodSpec(
            "R2SCAN50",
            (("MGGA_X_R2SCAN", Fraction(1, 2)), ("MGGA_C_R2SCAN", Fraction(1))),
            exact_exchange=Fraction(1, 2),
        ),
        "R2SCAN-3c": MethodSpec(
            "R2SCAN-3c",
            (("MGGA_X_R2SCAN", Fraction(1)), ("MGGA_C_R2SCAN", Fraction(1))),
            dispersion=r2scan3c_d4_eeq(),
            basis=r2scan3c_def2_mtzvpp_h_ar(),
            gcp=r2scan3c_gcp(),
        ),
        "GQC-RXN-3C-ELEC": MethodSpec(
            "GQC-RXN-3C-ELEC",
            (("MGGA_X_GQC_RXN_3C", Fraction(1)), ("MGGA_C_GQC_RXN_3C", Fraction(1))),
            short_range_exchange=Fraction(1, 10),
            long_range_exchange=Fraction(1, 1),
            range_omega=Fraction(3, 10),
        ),
        "GQC-RXN-3C": MethodSpec(
            "GQC-RXN-3C",
            (("MGGA_X_GQC_RXN_3C", Fraction(1)), ("MGGA_C_GQC_RXN_3C", Fraction(1))),
            short_range_exchange=Fraction(1, 10),
            long_range_exchange=Fraction(1, 1),
            range_omega=Fraction(3, 10),
            dispersion=gqc_rxn3c_d4_eeq(),
            basis=gqc_rxn3c_ma_def2_svp_pol(),
        ),
        "PBE0": MethodSpec(
            "PBE0",
            (("GGA_X_PBE", Fraction(3, 4)), ("GGA_C_PBE", Fraction(1))),
            exact_exchange=Fraction(1, 4),
        ),
        "HSE06": MethodSpec(
            "HSE06",
            (
                ("GGA_X_WPBEH_0", Fraction(1)),
                ("GGA_X_WPBEH", Fraction(-1, 4)),
                ("GGA_C_PBE", Fraction(1)),
            ),
            short_range_exchange=Fraction(1, 4),
            range_omega=Fraction(11, 100),
        ),
        "PBE50": MethodSpec(
            "PBE50",
            (("GGA_X_PBE", Fraction(1, 2)), ("GGA_C_PBE", Fraction(1))),
            exact_exchange=Fraction(1, 2),
        ),
        "BLYP": MethodSpec(
            "BLYP",
            (("GGA_X_B88", Fraction(1)), ("GGA_C_LYP", Fraction(1))),
        ),
        "BP86": MethodSpec(
            "BP86",
            (("GGA_X_B88", Fraction(1)), ("GGA_C_P86", Fraction(1))),
        ),
        "B3P86V5": MethodSpec(
            "B3P86V5",
            (
                ("LDA_X", Fraction(2, 25)),
                ("GGA_X_B88", Fraction(18, 25)),
                ("LDA_C_VWN", Fraction(19, 100)),
                ("GGA_C_P86", Fraction(81, 100)),
            ),
            exact_exchange=Fraction(1, 5),
        ),
        "X3LYP": MethodSpec(
            "X3LYP",
            (
                ("LDA_X", Fraction(73, 1000)),
                ("GGA_X_B88", Fraction(108477, 200000)),
                ("GGA_X_PW91", Fraction(33323, 200000)),
                ("LDA_C_VWN_RPA", Fraction(129, 1000)),
                ("GGA_C_LYP", Fraction(871, 1000)),
            ),
            exact_exchange=Fraction(109, 500),
        ),
        "X3LYP5": MethodSpec(
            "X3LYP5",
            (
                ("LDA_X", Fraction(73, 1000)),
                ("GGA_X_B88", Fraction(108477, 200000)),
                ("GGA_X_PW91", Fraction(33323, 200000)),
                ("LDA_C_VWN", Fraction(129, 1000)),
                ("GGA_C_LYP", Fraction(871, 1000)),
            ),
            exact_exchange=Fraction(109, 500),
        ),
        "BHANDH": MethodSpec(
            "BHANDH",
            (("LDA_X", Fraction(1, 2)), ("GGA_C_LYP", Fraction(1))),
            exact_exchange=Fraction(1, 2),
        ),
        "BHANDHLYP": MethodSpec(
            "BHANDHLYP",
            (("GGA_X_B88", Fraction(1, 2)), ("GGA_C_LYP", Fraction(1))),
            exact_exchange=Fraction(1, 2),
        ),
        "PBE-D3(BJ)": MethodSpec(
            "PBE-D3(BJ)",
            (("GGA_X_PBE", Fraction(1)), ("GGA_C_PBE", Fraction(1))),
            dispersion=pbe_d3_bj_spec(),
        ),
        "PBE-D3(BJ)-ATM": MethodSpec(
            "PBE-D3(BJ)-ATM",
            (("GGA_X_PBE", Fraction(1)), ("GGA_C_PBE", Fraction(1))),
            dispersion=pbe_d3_bj_atm_spec(),
        ),
        "PBE-D3(0)": MethodSpec(
            "PBE-D3(0)",
            (("GGA_X_PBE", Fraction(1)), ("GGA_C_PBE", Fraction(1))),
            dispersion=pbe_d3_zero_spec(),
        ),
        "PBE-D4(BJ-EEQ-ATM)": MethodSpec(
            "PBE-D4(BJ-EEQ-ATM)",
            (("GGA_X_PBE", Fraction(1)), ("GGA_C_PBE", Fraction(1))),
            dispersion=pbe_d4_eeq_spec(),
        ),
        "PBE0-D3(BJ)": MethodSpec(
            "PBE0-D3(BJ)",
            (("GGA_X_PBE", Fraction(3, 4)), ("GGA_C_PBE", Fraction(1))),
            exact_exchange=Fraction(1, 4),
            dispersion=pbe0_d3_bj_spec(),
        ),
        "PBE0-D3(0)": MethodSpec(
            "PBE0-D3(0)",
            (("GGA_X_PBE", Fraction(3, 4)), ("GGA_C_PBE", Fraction(1))),
            exact_exchange=Fraction(1, 4),
            dispersion=pbe0_d3_zero_spec(),
        ),
        **_GENERATED_LIBXC_METHOD_SPECS,
        **_GENERATED_SPLIT_HYBRID_METHOD_SPECS,
        "B3LYP-D3(BJ)": replace(
            _GENERATED_LIBXC_METHOD_SPECS["B3LYP"],
            identifier="B3LYP-D3(BJ)",
            dispersion=b3lyp_d3_bj_spec(),
        ),
        "BLYP-D3(BJ)": MethodSpec(
            "BLYP-D3(BJ)",
            (("GGA_X_B88", Fraction(1)), ("GGA_C_LYP", Fraction(1))),
            dispersion=d3_bj_spec_for_method("BLYP"),
        ),
        "SCAN-D3(BJ)": MethodSpec(
            "SCAN-D3(BJ)",
            (("MGGA_X_SCAN", Fraction(1)), ("MGGA_C_SCAN", Fraction(1))),
            dispersion=d3_bj_spec_for_method("SCAN"),
        ),
        "R2SCAN-D3(BJ)": MethodSpec(
            "R2SCAN-D3(BJ)",
            (("MGGA_X_R2SCAN", Fraction(1)), ("MGGA_C_R2SCAN", Fraction(1))),
            dispersion=d3_bj_spec_for_method("R2SCAN"),
        ),
        "R2SCANH-D3(BJ)": MethodSpec(
            "R2SCANH-D3(BJ)",
            (("MGGA_X_R2SCAN", Fraction(9, 10)), ("MGGA_C_R2SCAN", Fraction(1))),
            exact_exchange=Fraction(1, 10),
            dispersion=d3_bj_spec_for_method("R2SCANH"),
        ),
        "R2SCAN0-D3(BJ)": MethodSpec(
            "R2SCAN0-D3(BJ)",
            (("MGGA_X_R2SCAN", Fraction(3, 4)), ("MGGA_C_R2SCAN", Fraction(1))),
            exact_exchange=Fraction(1, 4),
            dispersion=d3_bj_spec_for_method("R2SCAN0"),
        ),
        "R2SCAN50-D3(BJ)": MethodSpec(
            "R2SCAN50-D3(BJ)",
            (("MGGA_X_R2SCAN", Fraction(1, 2)), ("MGGA_C_R2SCAN", Fraction(1))),
            exact_exchange=Fraction(1, 2),
            dispersion=d3_bj_spec_for_method("R2SCAN50"),
        ),
        # Canonical double-hybrid DFT recipes (exact rational coefficients;
        # matching D4 composites resolve automatically via d4_eeq_spec_for_method).
        "B2PLYP": MethodSpec(
            "B2PLYP",
            (("GGA_X_B88", Fraction(47, 100)), ("GGA_C_LYP", Fraction(73, 100))),
            exact_exchange=Fraction(53, 100),
            pt2_correlation=PT2CorrelationSpec(Fraction(27, 100), Fraction(27, 100)),
        ),
        "B2PLYP-D3(BJ)": MethodSpec(
            "B2PLYP-D3(BJ)",
            (("GGA_X_B88", Fraction(47, 100)), ("GGA_C_LYP", Fraction(73, 100))),
            exact_exchange=Fraction(53, 100),
            dispersion=d3_bj_spec_for_method("B2PLYP"),
            pt2_correlation=PT2CorrelationSpec(Fraction(27, 100), Fraction(27, 100)),
        ),
        "B2GPPLYP": MethodSpec(
            "B2GPPLYP",
            (("GGA_X_B88", Fraction(35, 100)), ("GGA_C_LYP", Fraction(64, 100))),
            exact_exchange=Fraction(65, 100),
            pt2_correlation=PT2CorrelationSpec(Fraction(36, 100), Fraction(36, 100)),
        ),
        "B2GPPLYP-D3(BJ)": MethodSpec(
            "B2GPPLYP-D3(BJ)",
            (("GGA_X_B88", Fraction(35, 100)), ("GGA_C_LYP", Fraction(64, 100))),
            exact_exchange=Fraction(65, 100),
            dispersion=d3_bj_spec_for_method("B2GPPLYP"),
            pt2_correlation=PT2CorrelationSpec(Fraction(36, 100), Fraction(36, 100)),
        ),
        "PBE0-DH": MethodSpec(
            "PBE0-DH",
            (("GGA_X_PBE", Fraction(1, 2)), ("GGA_C_PBE", Fraction(7, 8))),
            exact_exchange=Fraction(1, 2),
            pt2_correlation=PT2CorrelationSpec(Fraction(1, 8), Fraction(1, 8)),
        ),
        "DSDPBEP86": MethodSpec(
            "DSDPBEP86",
            (("GGA_X_PBE", Fraction(31, 100)), ("GGA_C_P86", Fraction(44, 100))),
            exact_exchange=Fraction(69, 100),
            pt2_correlation=PT2CorrelationSpec(Fraction(52, 100), Fraction(22, 100)),
        ),
        "DSDPBEP86-D3(BJ)": MethodSpec(
            "DSDPBEP86-D3(BJ)",
            (("GGA_X_PBE", Fraction(31, 100)), ("GGA_C_P86", Fraction(44, 100))),
            exact_exchange=Fraction(69, 100),
            dispersion=d3_bj_spec_for_method("DSDPBEP86"),
            pt2_correlation=PT2CorrelationSpec(Fraction(52, 100), Fraction(22, 100)),
        ),
        "DSDBLYP": MethodSpec(
            "DSDBLYP",
            (("GGA_X_B88", Fraction(31, 100)), ("GGA_C_LYP", Fraction(54, 100))),
            exact_exchange=Fraction(69, 100),
            pt2_correlation=PT2CorrelationSpec(Fraction(46, 100), Fraction(37, 100)),
        ),
        "DSDBLYP-D3(BJ)": MethodSpec(
            "DSDBLYP-D3(BJ)",
            (("GGA_X_B88", Fraction(31, 100)), ("GGA_C_LYP", Fraction(54, 100))),
            exact_exchange=Fraction(69, 100),
            dispersion=d3_bj_spec_for_method("DSDBLYP"),
            pt2_correlation=PT2CorrelationSpec(Fraction(46, 100), Fraction(37, 100)),
        ),
        "R2SCAN0-DH": MethodSpec(
            "R2SCAN0-DH",
            (("MGGA_X_R2SCAN", Fraction(1, 2)), ("MGGA_C_R2SCAN", Fraction(7, 8))),
            exact_exchange=Fraction(1, 2),
            pt2_correlation=PT2CorrelationSpec(Fraction(1, 8), Fraction(1, 8)),
        ),
    }
)


def _d4_composite_method_spec(identifier: str) -> MethodSpec | None:
    """Compose a catalog electronic method with its exact pinned D4 fit."""
    if not identifier.endswith(D4_METHOD_SUFFIX):
        return None
    from ._generated_xc_aliases import METHOD_ALIASES

    requested_base = identifier[: -len(D4_METHOD_SUFFIX)]
    canonical_base = METHOD_ALIASES.get(requested_base, requested_base)
    base = METHOD_CATALOG.get(canonical_base)
    if base is None:
        return None
    if base.dispersion is not None or base.basis is not None or base.gcp is not None:
        return None
    try:
        correction = d4_eeq_spec_for_method(canonical_base)
    except KeyError:
        return None
    return replace(base, identifier=identifier, dispersion=correction)


def d4_composite_method_identifiers() -> tuple[str, ...]:
    """Return D4 composites derivable from MethodIR names and the pinned catalog."""
    from ._generated_xc_aliases import METHOD_ALIASES

    identifiers: list[str] = []
    for identifier in (*METHOD_CATALOG, *METHOD_ALIASES):
        canonical = METHOD_ALIASES.get(identifier, identifier)
        base = METHOD_CATALOG.get(canonical)
        if base is None:
            continue
        if (
            base.dispersion is not None
            or base.basis is not None
            or base.gcp is not None
        ):
            continue
        try:
            d4_eeq_spec_for_method(canonical)
        except KeyError:
            continue
        identifiers.append(f"{identifier}{D4_METHOD_SUFFIX}")
    return tuple(sorted(set(identifiers)))


def resolve_method(
    method: typing.Any, *, spin: typing.Any = "unpolarized"
) -> typing.Any:
    """Resolve an audited name or explicit ``MethodSpec`` into canonical MethodIR."""
    if spin not in _SPINS:
        raise UnsupportedMethod(f"unsupported spin mode {spin!r}")
    if isinstance(method, str):
        from ._generated_xc_aliases import METHOD_ALIASES

        requested_identifier = method
        canonical_identifier = METHOD_ALIASES.get(method, method)
        try:
            spec = METHOD_CATALOG[canonical_identifier]
        except KeyError as error:
            spec = _d4_composite_method_spec(requested_identifier)
            if spec is None:
                raise UnsupportedMethod(f"unknown DFT method {method!r}") from error
        if (
            canonical_identifier != requested_identifier
            and spec.identifier != requested_identifier
        ):
            spec = replace(spec, identifier=requested_identifier)
    elif isinstance(method, MethodSpec):
        spec = method
        if spec.identifier in ("R2SCAN-3c", "GQC-RXN-3C"):
            canonical = METHOD_CATALOG[spec.identifier]
            if spec.basis != canonical.basis or _method_primitives(
                spec, spin
            ) != _method_primitives(canonical, spin):
                raise UnsupportedMethod(
                    f"{spec.identifier} is a canonical manifest; changed defining "
                    "components require a different explicit identifier"
                )
    else:
        raise TypeError("method must be a catalog name or MethodSpec")

    return MethodIR(
        spec.identifier, spin, _method_primitives(spec, spin), basis=spec.basis
    )


def _method_primitives(spec: typing.Any, spin: typing.Any) -> typing.Any:
    """One construction path shared by resolution and canonical graph validation."""
    components = _canonical_components(spec.semilocal_components)
    primitives: list[MethodPrimitive] = []
    if components:
        functional = FunctionalSpec(
            identifier="method-ir-semilocal",
            components=components,
            spin=spin,
            version=XC_VERSION,
            range_omega=spec.range_omega,
        )
        primitives.append(SemilocalXCPrimitive(functional))
    if spec.exact_exchange:
        primitives.append(ExactExchangePrimitive(spec.exact_exchange))
    if spec.short_range_exchange:
        primitives.append(
            RangeSeparatedExchangePrimitive(
                spec.short_range_exchange, spec.range_omega, SHORT_RANGE
            )
        )
    if spec.long_range_exchange:
        primitives.append(
            RangeSeparatedExchangePrimitive(
                spec.long_range_exchange, spec.range_omega, LONG_RANGE
            )
        )
    if spec.nonlocal_correlation is not None:
        primitives.append(NonlocalCorrelationPrimitive(spec.nonlocal_correlation))
    if not primitives:
        raise UnsupportedMethod("method components cancel to an empty graph")
    if spec.dispersion is not None:
        primitives.append(DispersionCorrectionPrimitive(spec.dispersion))
    if spec.gcp is not None:
        primitives.append(GeometricCounterpoisePrimitive(spec.gcp))
    if spec.pt2_correlation is not None:
        primitives.append(PT2CorrelationPrimitive(spec.pt2_correlation))
    return tuple(primitives)
