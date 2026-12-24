"""Immutable native semilocal KS model and execution controls.

The compiler's FunctionalSpec supplies composition and ingredient requirements.
Native SCF has its own audited tail/spin domain, distinct from the compiler's
interior-only reference contract. Unsupported compositions fail before prepare.
"""

import math
import typing
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field, replace
from fractions import Fraction

if typing.TYPE_CHECKING:
    from ._named_ks import NamedExecutionPolicy

from generativeqc_compiler.common.provenance import canonical_hash
from generativeqc_compiler.dft._generated_native_semilocal import (
    SCF_DOMAIN_BY_VERSION,
    SEMILOCAL_FAMILIES,
)
from generativeqc_compiler.dft.grid import (
    GridPolicy,
    GridSpec,
    checked_int,
    grid_policy_provenance,
)
from generativeqc_compiler.dft.nonlocal_policy import (
    MOLECULAR_VV10_DENSITY_POLICY,
    MOLECULAR_VV10_DENSITY_THRESHOLD,
    MOLECULAR_VV10_WEIGHT_THRESHOLD,
)
from generativeqc_compiler.method import (
    D4_METHOD_SUFFIX,
    METHOD_ALIASES,
    METHOD_CATALOG,
    ChgSpec,
    D3Spec,
    D4Spec,
    DispersionCorrectionPrimitive,
    MethodIR,
    SemilocalXCPrimitive,
    compile_ks_execution_plan,
    d4_composite_method_identifiers,
    resolve_method,
)
from generativeqc_compiler.method.host_range_point import (
    find_point as find_host_range_point,
)
from generativeqc_compiler.method.host_range_point import (
    registration_aliases as range_registration_aliases,
)
from generativeqc_compiler.method.native_carriers import (
    electronic_carrier,
)
from generativeqc_compiler.method.native_carriers import (
    is_pbe_d4_composition as _is_pbe_d4_composition,
)
from generativeqc_compiler.xc._generated_split_hybrids import SPLIT_HYBRIDS
from generativeqc_compiler.xc.automatic_semilocal import (
    AUTOMATIC_SCF_DOMAIN,
    automatic_composition_name,
    automatic_functional_code,
    automatic_scf_domain,
)
from generativeqc_compiler.xc.density_work import DENSITY_WORK_DOMAIN
from generativeqc_compiler.xc.host_range_point import DOMAIN as HOST_RANGE_DOMAIN
from generativeqc_compiler.xc.spec import (
    CATALOG,
    FunctionalSpec,
    functional,
)

from ._api_types import Shell
from ._generated_methods import NAMED_KS_ALIASES
from ._xc_user_ks import FUNCTIONAL_CODE as USER_XC_FUNCTIONAL_CODE
from ._xc_user_ks import SCF_DOMAIN as USER_XC_SCF_DOMAIN
from ._xc_user_ks import user_xc
from .basis import BasisSet

SCF_DOMAIN = SCF_DOMAIN_BY_VERSION[1]
B3LYP_SCF_DOMAIN = SCF_DOMAIN_BY_VERSION[2]
WB97MV_SCF_DOMAIN = SCF_DOMAIN_BY_VERSION[3]
SPLIT_HYBRID_SCF_DOMAIN = "libxc-7.0/split-global-hybrid-v1"
_NATIVE_SCF_DOMAINS = frozenset(
    (
        *SCF_DOMAIN_BY_VERSION.values(),
        SPLIT_HYBRID_SCF_DOMAIN,
        AUTOMATIC_SCF_DOMAIN,
        DENSITY_WORK_DOMAIN,
        USER_XC_SCF_DOMAIN,
        HOST_RANGE_DOMAIN,
    )
)

_AUTOMATIC_LIBXC_PREFIXES = (
    ("libxc-uks:", "polarized"),
    ("libxc-rks:", "unpolarized"),
    ("libxc:", "unpolarized"),
)


def _automatic_libxc_prefix(method: typing.Any) -> tuple[str, str] | None:
    if not isinstance(method, str):
        return None
    lowered = method.lower()
    for prefix, spin in _AUTOMATIC_LIBXC_PREFIXES:
        if lowered.startswith(prefix):
            return prefix, spin
    return None


def _native_libxc_alias_registered(library: typing.Any, selector: str) -> bool:
    """Use the selected registry, including authoritative successful misses."""
    from ._named_ks import registry_carrier

    return registry_carrier(library, _named_catalog_selector(selector)) is not None


def parse_automatic_libxc_selector(
    method: typing.Any, *, native_library: typing.Any = None
) -> tuple[str, str] | None:
    """Resolve catalog-backed built-ins before dynamic Libxc selectors.

    A native registry hit reserves the spelling for its named program. Misses
    retain compiler-owned dynamic and unsupported-method classification; calls
    without a selected library keep the pure-Python resolver contract.
    """
    prefix = _automatic_libxc_prefix(method)
    if prefix is None:
        return None
    prefix, spin = prefix
    name = method[len(prefix) :].strip().upper()
    if not name:
        raise ValueError("Libxc selector requires a functional registration name")
    if native_library is not None and _native_libxc_alias_registered(
        native_library, method.lower()
    ):
        return None
    if name.lower() in _PUBLIC_DFT_IDENTIFIERS:
        return None
    automatic_functional_code(name)
    return name, spin


def _named_catalog_selector(selector: str) -> str:
    """Use the catalog spelling of an already classified named Libxc selector."""
    for prefix, spin in _AUTOMATIC_LIBXC_PREFIXES:
        if selector.startswith(prefix):
            canonical = "libxc:" if spin == "unpolarized" else "libxc-uks:"
            return canonical + selector[len(prefix) :].strip()
    return selector


def _public_dft_identifier_index() -> dict[str, str]:
    result = {identifier.lower(): identifier for identifier in METHOD_CATALOG}
    for alias, canonical in METHOD_ALIASES.items():
        key = alias.lower()
        existing = result.get(key)
        if existing is not None and existing != canonical:
            raise RuntimeError(f"ambiguous public DFT selector {alias!r}")
        # Preserve the requested alias in MethodIR provenance; resolve_method()
        # still maps it to the canonical mathematical specification.
        result[key] = alias
    for registration, canonical in range_registration_aliases():
        result.setdefault(registration.lower(), canonical)
    for identifier in d4_composite_method_identifiers():
        result[identifier.lower()] = identifier
        base = identifier[: -len(D4_METHOD_SUFFIX)]
        short = f"{base}-D4".lower()
        existing = result.get(short)
        if existing is not None and existing != identifier:
            raise RuntimeError(f"ambiguous public D4 selector {short!r}")
        result[short] = identifier
    return result


_PUBLIC_DFT_IDENTIFIERS = _public_dft_identifier_index()


def _public_dft_binding(method: typing.Any) -> tuple[str, str]:
    if not isinstance(method, str):
        raise TypeError("KS options require a string RKS/UKS method selector")
    selector = method.lower()
    for prefix, spin in _AUTOMATIC_LIBXC_PREFIXES:
        if selector.startswith(prefix):
            identifier = _PUBLIC_DFT_IDENTIFIERS.get(selector[len(prefix) :].strip())
            if identifier is None:
                raise ValueError(f"unknown DFT method selector {method!r}")
            return identifier, spin
    selector = NAMED_KS_ALIASES.get(selector, selector)
    if selector.endswith("-rks"):
        spin, stem = "unpolarized", selector[:-4]
    elif selector.endswith("-uks"):
        spin, stem = "polarized", selector[:-4]
    else:
        raise ValueError("KS options require an explicit RKS/UKS method selector")
    identifier = _PUBLIC_DFT_IDENTIFIERS.get(stem)
    if identifier is None:
        raise ValueError(f"unknown DFT method selector {method!r}")
    return identifier, spin


@dataclass(frozen=True)
class KsOptions:
    """A snapshotted native KS composition, quadrature, and bounded XC tile.

    RKS requires unpolarized MethodIR semantics; UKS requires polarized. Native
    execution accepts audited LDA/PBE/r2SCAN plus canonical B3LYP. CPU global
    hybrids consume MethodIR-owned full-range exact exchange through common J/K.
    CUDA hybrids and unsupported primitive families fail closed. A different
    model requires a new prepared owner.

    nonlocal_grid independently prescribes VV10/rVV10 quadrature. When omitted,
    Treutler XC grids keep VV10 at level 3 even if XC is tighter; an explicit
    legacy XC grid retains the shared-grid path. Supplying the same complete
    GridSpec explicitly also retains sharing. Matching point counts alone
    never authorize sharing points or weights.

    tile_points=None requests native automatic SCF tiling; a positive integer
    fixes the tile exactly. Ordinary CUDA semilocal-XC execution defaults to
    1024 points for both SCF and forces, with bounded allocation-failure retries.
    CPU and resource-constrained execution default to 256 points. With at least
    1 GiB of free device memory, CUDA nonlocal owners below 512 AOs use 1024 SCF
    points for unconstrained, device-fused, strict-FP64 RKS with gradient-dependent
    XC and FP64 matrix acceleration, with no application precision budget.
    Their automatic force tile stays at 256. Large CUDA nonlocal owners have a
    separate native policy. An explicit force tile wins independently of the
    automatic SCF choice.

    force_tile_points optionally bounds CUDA stationary-force batches independently
    of the SCF tile (1..4096 points). None preserves the existing force policy.
    It changes neither scientific controls nor CPU tiling and remains subject to
    the complete native force arena and nonlocal memory budgets.

    ``exchange_provider="cosx-v1"`` requests versioned full-range COSX K,
    rather than the default exchange provider. Native preparation admits only
    uncorrected FP64 CUDA PBE0 and B3LYP with explicit CUDA RI-J. This path
    uses native host XC with separate XC and COSX grids.
    """

    functional: FunctionalSpec | None = None
    composition: MethodIR | None = None
    grid: GridSpec | None = None
    grid_accuracy: str = "standard"
    # None delegates SCF tiling to the native preparation policy. An integer,
    # including the old default 256, is an exact user override.
    tile_points: int | None = None
    # None preserves the native force owner's existing tile. An explicit
    # force bound is independent of SCF and remains subject to arena admission.
    force_tile_points: int | None = None
    xc_schedule: str = "device_fused"
    exchange_provider: str | None = None
    scf_domain: str = SCF_DOMAIN
    # Finite capacity for the full-grid pair/force owners. Actual allocation is
    # shape-sized; a caller-specified smaller cap remains a hard admission gate.
    nonlocal_memory_budget_bytes: int = 1 << 30
    nonlocal_grid: GridSpec | None = None
    _precision_budget: tuple[float, float, float] | None = field(
        default=None, repr=False
    )
    _method_ir: MethodIR | None = field(default=None, init=False, repr=False)
    # The exact default binding may supply this without lowering a graph.
    # Replacing options drops the receipt along with the authenticated graph.
    _named_has_nonlocal: bool | None = field(
        default=None, init=False, repr=False, compare=False
    )
    # Only resolution may bind this immutable option snapshot to a selector.
    # dataclasses.replace resets it, so changed/profile-selected options require
    # fresh validation. It is execution provenance, not scientific identity.
    _resolved_selector: str | None = field(
        default=None, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        """Validate exclusive functional/composition inputs, grid, schedule, and budget."""
        if self.exchange_provider not in (None, "cosx-v1"):
            raise ValueError("KS exchange_provider must be None or 'cosx-v1'")
        if self.exchange_provider and (
            self.nonlocal_grid is not None or self._precision_budget is not None
        ):
            raise ValueError(
                "COSX-v1 does not support these nonlocal or precision controls"
            )
        if self._precision_budget is not None and (
            not isinstance(self._precision_budget, tuple)
            or len(self._precision_budget) != 3
            or any(
                not math.isfinite(value) or value < 0
                for value in self._precision_budget
            )
            or self._precision_budget[0] == 0
        ):
            raise ValueError("invalid application precision allowances")
        if self.functional is not None and not isinstance(
            self.functional, FunctionalSpec
        ):
            raise TypeError("KS functional must be a FunctionalSpec")
        if self.composition is not None and not isinstance(self.composition, MethodIR):
            raise TypeError("KS composition must be a resolved MethodIR")
        if self.functional is not None and self.composition is not None:
            raise ValueError("provide KS functional or composition, not both")
        if self.grid is not None and not isinstance(self.grid, GridSpec):
            raise TypeError("KS grid must be a GridSpec or None")
        if self.nonlocal_grid is not None and not isinstance(
            self.nonlocal_grid, GridSpec
        ):
            raise TypeError("KS nonlocal_grid must be a GridSpec or None")
        if self.grid_accuracy not in ("standard", "tight"):
            raise ValueError("KS grid_accuracy must be 'standard' or 'tight'")
        if self.tile_points is not None:
            checked_int(self.tile_points, "KS XC tile points")
        if self.force_tile_points is not None:
            checked_int(self.force_tile_points, "force_tile_points")
        if self.xc_schedule not in ("device_fused", "host_unfused"):
            raise ValueError("KS XC schedule must be 'device_fused' or 'host_unfused'")
        if self.scf_domain not in _NATIVE_SCF_DOMAINS:
            raise NotImplementedError("unsupported native KS tail/spin domain policy")
        if (
            type(self.nonlocal_memory_budget_bytes) is not int
            or not 0 < self.nonlocal_memory_budget_bytes < 2**64
        ):
            raise ValueError(
                "nonlocal_memory_budget_bytes must be a positive uint64 integer"
            )

    @property
    def method_ir(self) -> typing.Any:
        """Resolved method graph consumed by this native KS option set."""
        if self._method_ir is None:
            raise ValueError("resolve KS options against a method first")
        return self._method_ir

    @property
    def has_separate_nonlocal_grid(self) -> bool:
        """Whether native-normalized quadratures require independent owners."""
        return self.nonlocal_grid is not None and (
            self.grid is None
            or _canonical_grid_spec(self.nonlocal_grid)
            != _canonical_grid_spec(self.grid)
        )

    @property
    def execution_plan(self) -> typing.Any:
        """Method-name-free scientific contribution plan for this KS calculation."""
        return compile_ks_execution_plan(self.method_ir)

    @property
    def coefficients(self) -> typing.Any:
        """Resolved (semilocal X, semilocal C, raw Fock K) coefficients."""
        if _is_pbe_d4_composition(self.method_ir):
            return (1.0, 1.0, 0.0)
        return ks_coefficients(self.method_ir)

    @property
    def has_nondefault_composition(self) -> bool:
        """Report whether coefficients differ from unit Coulomb/XC without exchange."""
        return self.coefficients != (1.0, 1.0, 0.0)

    @property
    def uses_host_xc_schedule(self) -> bool:
        """Report whether the selected XC schedule runs outside device-fused execution."""
        return self.exchange_provider is not None or self.xc_schedule != "device_fused"

    @property
    def has_nonlocal_correlation(self) -> bool:
        """Report whether the resolved execution plan includes nonlocal correlation."""
        if self._named_has_nonlocal is not None:
            return self._named_has_nonlocal
        return self.execution_plan.nonlocal_correlation is not None

    @property
    def has_range_exchange(self) -> bool:
        """Report whether the plan includes short-range or long-range exchange."""
        return any(
            term.operator in ("short-range", "long-range")
            for term in self.execution_plan.exchange
        )

    @property
    def ao_order(self) -> typing.Any:
        """SCF needs the potential; GGA/meta-GGA compositions need first AO jets."""
        if custom := user_xc(self._method_ir):
            return int("sigma" in custom.expression.ingredients)
        if self.functional is None:
            raise ValueError("resolve KS options against a method first")
        return int("sigma" in self.functional.ingredients)

    def to_payload(self) -> typing.Any:
        """Keep composition provenance and the effective SCF domain explicit."""
        custom = user_xc(self._method_ir)
        if self.functional is None and custom is None:
            raise ValueError("resolve KS options against a method first")
        if self.grid is None:
            raise ValueError("resolve KS grid policy against a method first")
        payload = {
            "functional": custom.to_payload()
            if custom
            else self.functional.to_payload(),
            "scf_domain": self.scf_domain,
            "grid": asdict(self.grid),
            "grid_provenance": grid_policy_provenance(self.grid),
            "tile_points": self.tile_points,
            "xc_schedule": self.xc_schedule,
            "required_ao_order": self.ao_order,
            "required_ingredients": custom.expression.ingredients
            if custom
            else self.functional.ingredients,
            "scalar_derivative_order": 1,
            "observable": "scf-energy",
        }
        if self._precision_budget is not None:
            payload["application_precision_budget"] = self._precision_budget
        if self.exchange_provider is not None:
            payload["exchange_provider"] = self.exchange_provider
            payload["xc_schedule"] = "host_unfused"
        if self.force_tile_points is not None:
            payload["force_tile_points"] = self.force_tile_points
        if self.has_separate_nonlocal_grid:
            payload["nonlocal_grid"] = asdict(self.nonlocal_grid)
            payload["nonlocal_grid_provenance"] = grid_policy_provenance(
                self.nonlocal_grid
            )
        if self._method_ir is not None:
            payload["method_ir"] = self._method_ir.to_payload()
            payload["method_ir_identity"] = self._method_ir.identity
            if self.execution_plan.nonlocal_correlation is not None:
                payload["nonlocal_memory_budget_bytes"] = (
                    self.nonlocal_memory_budget_bytes
                )
        if self.scf_domain == WB97MV_SCF_DOMAIN or (
            self._method_ir is not None
            and self.has_nonlocal_correlation
            and is_canonical_r2scan_rvv10(self._method_ir)
        ):
            payload["nonlocal_density_policy"] = {
                "version": MOLECULAR_VV10_DENSITY_POLICY,
                "threshold": str(MOLECULAR_VV10_DENSITY_THRESHOLD),
                "active_comparison": ">=",
                "weight_threshold": str(MOLECULAR_VV10_WEIGHT_THRESHOLD),
                "weight_active_comparison": "abs >",
            }
        return payload

    @property
    def identity(self) -> typing.Any:
        """Return the canonical hash of the serialized KS options."""
        return canonical_hash(self.to_payload())


@dataclass(frozen=True)
class ProfiledKsSelection:
    """Batch-local KS options plus exact-profile qualification provenance."""

    options: KsOptions | None
    exact_profile_match: bool = False


def _canonical_grid_spec(spec: GridSpec) -> GridSpec:
    """Mirror native v1's implicit unit-radius representation for equality."""
    if spec.version != 1:
        return spec
    return replace(
        spec,
        element_radii=tuple(
            (number, radius) for number, radius in spec.element_radii if radius != 1.0
        ),
    )


def _is_screened_short_range_hse06_plan(plan: typing.Any) -> bool:
    """Match screened short-range HSE06 plans (0.25 SR-EXX + screened PBE exchange + GGA_C_PBE)."""
    if (
        plan.nonlocal_correlation is not None
        or plan.post_scf
        or len(plan.exchange) != 1
    ):
        return False
    term = plan.exchange[0]
    if (
        term.operator != "short-range"
        or term.coefficient != Fraction(1, 4)
        or not (term.omega > 0)
    ):
        return False
    func = plan.semilocal.functional
    if func.range_omega != term.omega:
        return False
    return dict(func.components) == {
        "GGA_X_WPBEH_0": Fraction(1),
        "GGA_X_WPBEH": Fraction(-1, 4),
        "GGA_C_PBE": Fraction(1),
    }


def _native_execution_plan(method_ir: typing.Any) -> typing.Any:
    """Project the common KS plan onto primitive lowerers available in native v2."""
    plan = compile_ks_execution_plan(method_ir)
    if plan.post_scf:
        raise NotImplementedError(
            "native KS electronic projection requires one semilocal XC primitive "
            "and supported exchange only; geometry-only post-SCF corrections "
            "require a separate qualified composition owner"
        )
    full_range = tuple(term for term in plan.exchange if term.operator == "full-range")
    range_terms = tuple(
        term for term in plan.exchange if term.operator in ("short-range", "long-range")
    )
    unsupported = tuple(
        term
        for term in plan.exchange
        if term.operator not in ("full-range", "short-range", "long-range")
    )
    if unsupported:
        raise NotImplementedError(
            "native KS execution plan requires unavailable lowerers: "
            + ", ".join(f"{term.operator}-exchange" for term in unsupported)
        )
    if full_range and range_terms:
        raise NotImplementedError(
            "native KS execution cannot mix full-range and range-separated exchange"
        )
    if len(full_range) > 1:
        raise NotImplementedError(
            "native KS accepts at most one full-range exchange contribution"
        )
    if range_terms:
        operators = {term.operator for term in range_terms}
        omegas = {term.omega for term in range_terms}
        if (len(range_terms) != 2 or operators != {"short-range", "long-range"}) and (
            find_host_range_point(plan) is None
            and not _is_screened_short_range_hse06_plan(plan)
        ):
            raise NotImplementedError(
                "native KS range separation requires one short- and one long-range exchange contribution"
            )
        if len(omegas) != 1:
            raise NotImplementedError(
                "native KS range-separated exchange requires one shared omega"
            )
    return plan


def _native_pbe_d4_semilocal(method_ir: typing.Any) -> typing.Any:
    if not _is_pbe_d4_composition(method_ir):
        raise NotImplementedError(
            "public PBE-D4 requires one PBE semilocal primitive plus one D4(BJ)-EEQ correction"
        )
    return typing.cast("SemilocalXCPrimitive", method_ir.primitives[0]).functional


def _dispersion_electronic_projection(method_ir: typing.Any) -> MethodIR | None:
    """Separate one dispersion receipt without changing the electronic graph.

    This projection selects the electronic carrier only. The full MethodIR
    remains authoritative for correction admission and native composition.
    Additional post-SCF operators remain in the graph and retain their gates.
    """
    from generativeqc_compiler.method.gcp import GeometricCounterpoisePrimitive
    from generativeqc_compiler.method.pt2 import PT2CorrelationPrimitive

    if not isinstance(method_ir, MethodIR):
        return None
    corrections = tuple(
        primitive
        for primitive in method_ir.primitives
        if isinstance(primitive, DispersionCorrectionPrimitive)
    )
    pt2_terms = tuple(
        primitive
        for primitive in method_ir.primitives
        if isinstance(primitive, PT2CorrelationPrimitive)
    )
    if not corrections and not pt2_terms:
        return None
    if len(corrections) > 1 or len(pt2_terms) > 1:
        return None
    if corrections and not isinstance(
        corrections[0].specification, (D3Spec, D4Spec, ChgSpec)
    ):
        return None
    has_gcp = any(
        isinstance(primitive, GeometricCounterpoisePrimitive)
        for primitive in method_ir.primitives
    )
    return replace(
        method_ir,
        identifier=f"{method_ir.identifier}/electronic",
        primitives=tuple(
            primitive
            for primitive in method_ir.primitives
            if not isinstance(
                primitive, (DispersionCorrectionPrimitive, PT2CorrelationPrimitive)
            )
        ),
        basis=method_ir.basis if has_gcp else None,
    )


def _native_semilocal(method_ir: typing.Any) -> typing.Any:
    return _native_execution_plan(method_ir).semilocal.functional


def _automatic_semilocal_name(method_ir: typing.Any) -> str | None:
    """Select generic code only after preserving existing semantic specializations."""
    if not isinstance(method_ir, MethodIR) or user_xc(method_ir):
        return None
    # Selection is a predicate: corrected compositions retain their existing
    # owner instead of entering the electronic-only native projection.
    plan = compile_ks_execution_plan(method_ir)
    if (
        plan.nonlocal_correlation is not None
        or plan.post_scf
        or plan.semilocal.functional.range_omega
    ):
        return None
    if len(plan.exchange) > 1 or any(
        term.operator != "full-range" or term.omega for term in plan.exchange
    ):
        return None
    if _split_hybrid_record(method_ir) is not None:
        return None
    try:
        _curated_semilocal_record(
            plan.semilocal.functional, plan=plan, method_ir=method_ir
        )
    except NotImplementedError:
        return automatic_composition_name(
            plan.semilocal.functional.components,
            plan.exchange[0].coefficient if plan.exchange else Fraction(0),
        )
    return None


def _split_hybrid_record(method_ir: typing.Any) -> typing.Any:
    """Return the generated split-hybrid record for one exact canonical MethodIR."""

    plan = _native_execution_plan(method_ir)
    components = dict(plan.semilocal.functional.components)
    for record in SPLIT_HYBRIDS.values():
        expected = {
            name: Fraction(coefficient) for name, coefficient in record["components"]
        }
        if components != expected:
            continue
        if len(plan.exchange) != 1:
            continue
        exchange = plan.exchange[0]
        if (
            exchange.operator == "full-range"
            and exchange.coefficient == Fraction(record["exact_exchange"])
            and exchange.omega == 0
        ):
            return record
    return None


def split_hybrid_df_force_admitted(
    method_ir: MethodIR, *, backend: str, xc_schedule: str
) -> bool:
    """Match the generated DF E+F provider without widening other hybrid routes.

    Existing non-split KS graphs retain their own provider admission. The
    native boundary checks exact K fraction, FP64, metric and spin contracts;
    the caller separately checks precision, Hamiltonian and resource budgets.
    """
    # Identify the split semilocal point program even if a caller modifies K.
    # A malformed exact-exchange fraction must not be misclassified as an
    # ordinary non-split hybrid and accidentally receive force capability.
    # Project off a single dispersion correction (e.g. intrinsic PBE-D4) since
    # composite force admission is checked separately by the caller.
    electronic = electronic_method_ir(method_ir)
    components = dict(
        _native_execution_plan(electronic).semilocal.functional.components
    )
    for record in SPLIT_HYBRIDS.values():
        expected = {
            name: Fraction(coefficient) for name, coefficient in record["components"]
        }
        if components == expected:
            if backend == "cpu":
                return _split_hybrid_record(electronic) is record
            return (
                record["cuda_df_energy_force"]
                and backend == "cuda"
                and xc_schedule == "device_fused"
                and _split_hybrid_record(electronic) is record
            )
    return True


def mixed_density_fitted_force_eligible(method_ir: MethodIR, *, backend: str) -> bool:
    """Admit fitted-primary composite forces by graph/provider capabilities.

    CPU and CUDA share graph admission, but qualify their own execution owners.
    DF owns full-range J/K; the prepared LR proof selects its independent fitted
    or Direct correction and matching derivative owner. Graph admission alone
    does not choose the radial approximation. The compiler's external source
    inventory and generated native family record must both agree. Basis,
    Hamiltonian, precision and backend checks remain with the public owner.
    Exact range-point recipes have a separate force owner; their point records
    do not carry the curated family's mixed-fitted capabilities.
    A zero LR correction cannot publish distinct SR/LR rows and stays rejected.
    """
    from generativeqc_compiler.method.stationary_gradient import (
        COMPOSITE_STATIONARY_EXTERNAL_SOURCES,
        SCF_POINT_MODEL,
        StationaryGradientPlan,
        StationaryMeanField,
    )

    if backend not in ("cpu", "cuda"):
        return False
    if is_canonical_r2scan_rvv10(method_ir):
        return True
    try:
        record = _native_semilocal_record(method_ir)
        execution = compile_ks_execution_plan(method_ir)
        parameters = ks_range_exchange_parameters(method_ir)
        gradient = StationaryGradientPlan(
            method_ir, StationaryMeanField(record["scf_domain"])
        )
    except (TypeError, ValueError, NotImplementedError):
        return False
    if parameters is None:
        return False
    if record["scf_domain"] == HOST_RANGE_DOMAIN:
        return (
            backend == "cpu"
            and execution.nonlocal_correlation is None
            and find_host_range_point(execution) is not None
        )
    short, long, omega = parameters
    if execution.nonlocal_correlation is None:
        if (
            bool(record.get("native_range_exchange"))
            and Fraction(record.get("range_omega", 0)) > 0
        ):
            return (
                bool(
                    record["cuda_ks"]
                    if backend == "cuda"
                    else record["stationary_ecp_gradient"]
                )
                and execution.semilocal.functional.range_omega
                == Fraction(record["range_omega"])
                and float(execution.semilocal.functional.range_omega) == omega
                and len(execution.exchange) == 2
                and omega > 0
                and short != long
                and gradient.external_source_names
                == ("exchange_short_range", "exchange_long_range")
            )
        # Range-only forces use the ordinary compiled CUDA geometry owner and
        # the native five-row mixed integral bridge on CUDA, or the native CPU
        # stationary DF force path on CPU.
        if backend == "cpu":
            return (
                bool(record["native_range_exchange"])
                and bool(record["stationary_ecp_gradient"])
                and len(execution.exchange) == 2
                and omega > 0
                and short != long
            )
        return (
            backend == "cuda"
            and record["cuda_ks"]
            and record["native_range_exchange"]
            and record["scf_domain"] == SCF_POINT_MODEL
            and execution.semilocal.functional.range_omega == 0
            and execution.semilocal.functional.ingredients == ("rho", "sigma")
            and len(execution.exchange) == 2
            and omega > 0
            and short != long
            and gradient.external_source_names
            == ("exchange_short_range", "exchange_long_range")
        )
    return (
        all(
            record[capability]
            for capability in (
                "native_range_exchange",
                "native_nonlocal_correlation",
                "molecular_nonlocal_domain",
                *(
                    ("cuda_ks", "cuda_nonlocal_correlation")
                    if backend == "cuda"
                    else ("stationary_ecp_gradient",)
                ),
            )
        )
        and execution.nonlocal_correlation is not None
        and len(execution.exchange) == 2
        and omega > 0
        and short != long
        and gradient.external_source_names == COMPOSITE_STATIONARY_EXTERNAL_SOURCES
    )


def cuda_mixed_density_fitted_force_eligible(method_ir: MethodIR) -> bool:
    """Compatibility spelling for the shared graph gate with CUDA providers."""
    return mixed_density_fitted_force_eligible(method_ir, backend="cuda")


def _explicit_force_basis_eligible(
    basis: BasisSet | Sequence[Shell], maximum_angular: int
) -> bool:
    """Check every shell, whether indexed by element or supplied per center."""
    if isinstance(basis, BasisSet):
        return all(
            shell.angular_momentum <= maximum_angular
            for element in basis.elements
            for shell in element.shells
        )
    return all(shell.angular_momentum <= maximum_angular for shell in basis)


def cuda_nonlocal_force_basis_eligible(basis: str | BasisSet | Sequence[Shell]) -> bool:
    """Match the resident CUDA nonlocal stationary owner's through-f basis domain.

    Integral derivatives come from the native stationary owner, not the generic
    SPD descriptor inventory. Method admission is structural and remains with
    the resolved execution plan; this helper only checks basis shape.
    """
    if isinstance(basis, str):
        return basis in ("sto-3g", "def2-svp", "def2-tzvp")
    return _explicit_force_basis_eligible(basis, 3)


def cuda_range_only_force_basis_eligible(
    basis: str | BasisSet | Sequence[Shell],
) -> bool:
    """Admit only the ordinary CUDA geometry owner's s/p/d basis domain.

    Native mixed integral sources do not extend the compiled geometry layout
    to f shells. The separate nonlocal owner has a larger through-f domain.
    """
    if isinstance(basis, str):
        return basis in ("sto-3g", "def2-svp")
    return _explicit_force_basis_eligible(basis, 2)


def cuda_global_hybrid_force_eligible(method_ir: MethodIR) -> bool:
    """Check derivative source coverage for an already admitted CUDA KS graph.

    Native preparation still enforces the SCF point-domain and composition
    contract. This adds no name-based method admission: only one semilocal
    source plus positive full-range exchange has a complete CUDA pullback.
    Range separation, dispersion and nonlocal correlation need other providers.
    """
    plan = compile_ks_execution_plan(method_ir)
    return (
        len(method_ir.primitives) == 2
        and plan.semilocal is not None
        and plan.semilocal.functional.ingredients
        in (("rho",), ("rho", "sigma"), ("rho", "sigma", "tau"))
        and len(plan.exchange) == 1
        and plan.exchange[0].operator == "full-range"
        and plan.exchange[0].coefficient > 0
        and plan.exchange[0].omega == 0
        and plan.nonlocal_correlation is None
    )


def cpu_stationary_all_electron_force_eligible(
    method_ir: MethodIR,
    *,
    dispersion_method_ir: MethodIR | None = None,
    basis_has_ecp: bool = False,
) -> bool:
    """Admit compiled CPU stationary force sources from graph capabilities.

    The generated semilocal registry owns stationary-gradient qualification.
    Full-range hybrids, canonical range+nonlocal graphs and separately composed
    dispersion corrections reuse that owner without a method-name whitelist.
    """
    if user_xc(method_ir):
        return dispersion_method_ir is None and not basis_has_ecp
    if dispersion_method_ir is None:
        # Probe canonical split hybrids without aborting on post-SCF graphs
        # (such as intrinsic PBE-D4) whose electronic projection is handled below.
        try:
            if _split_hybrid_record(method_ir) is not None:
                return True
        except (TypeError, ValueError, NotImplementedError):
            pass
    correction_graph = dispersion_method_ir or method_ir
    corrections = tuple(
        primitive
        for primitive in correction_graph.primitives
        if isinstance(primitive, DispersionCorrectionPrimitive)
    )
    has_dispersion = len(corrections) == 1 and isinstance(
        corrections[0].specification, (D3Spec, D4Spec, ChgSpec)
    )
    if dispersion_method_ir is not None and not has_dispersion:
        return False
    try:
        record = _native_semilocal_record(method_ir)
        plan = compile_ks_execution_plan(method_ir)
    except (TypeError, ValueError, NotImplementedError):
        return False
    full_range = (
        len(plan.exchange) == 1
        and plan.exchange[0].operator == "full-range"
        and plan.exchange[0].coefficient > 0
        and plan.exchange[0].omega == 0
    )
    nonlocal_range = plan.nonlocal_correlation is not None and {
        term.operator for term in plan.exchange
    } == {"short-range", "long-range"}
    canonical_rsh = (
        plan.nonlocal_correlation is None
        and bool(record.get("native_range_exchange"))
        and Fraction(record.get("range_omega", 0)) > 0
        and {term.operator for term in plan.exchange} == {"short-range", "long-range"}
    )
    host_range_only = (
        plan.nonlocal_correlation is None
        and any(
            term.operator in ("short-range", "long-range") for term in plan.exchange
        )
        and find_host_range_point(plan) is not None
    )
    canonical_r2scan_rvv10 = is_canonical_r2scan_rvv10(method_ir)
    # This is a candidate capability only. The native prepared owner still
    # authenticates the actual basis, integral work bound and final-state token.
    exchange, correlation, _ = ks_coefficients(electronic_method_ir(method_ir))
    exact_exchange = (
        float(plan.exchange[0].coefficient) if len(plan.exchange) == 1 else 0.0
    )
    native_profile = (
        not plan.nonlocal_correlation
        and not any(term.operator != "full-range" for term in plan.exchange)
        and any(
            (2 if method_ir.spin == "polarized" else 1) in spins
            and float(Fraction(exact_profile)) == exact_exchange
            and float(Fraction(exchange_profile)) == exchange
            and float(Fraction(correlation_profile)) == correlation
            for spins, exact_profile, exchange_profile, correlation_profile in record[
                "cpu_stationary_force_profiles"
            ]
        )
    )
    if basis_has_ecp:
        return native_profile or (
            bool(record["stationary_ecp_gradient"])
            and (
                has_dispersion
                or canonical_rsh
                or (full_range and record["coefficient_policy"] == "native-scales")
            )
        )
    return (
        native_profile
        or canonical_r2scan_rvv10
        or host_range_only
        or (
            bool(record["stationary_ecp_gradient"])
            and (has_dispersion or full_range or nonlocal_range or canonical_rsh)
        )
    )


def electronic_method_ir(method_ir: MethodIR) -> MethodIR:
    """Project one D3/D4 correction away without inspecting its method name."""
    return _dispersion_electronic_projection(method_ir) or method_ir


def stationary_second_order_eligible(method_ir: MethodIR) -> bool:
    """Check the manifest-owned public stationary HVP/Hessian qualification."""
    try:
        record = _native_semilocal_record(method_ir)
        plan = compile_ks_execution_plan(method_ir)
    except (TypeError, ValueError, NotImplementedError):
        return False
    return (
        bool(record["stationary_second_order"])
        and method_ir.spin == "unpolarized"
        and not plan.exchange
        and plan.nonlocal_correlation is None
        and not plan.post_scf
        and ks_coefficients(method_ir) == (1.0, 1.0, 0.0)
    )


def composite_stationary_second_order_eligible(method_ir: MethodIR) -> bool:
    """Admit only the independently qualified physical-spin WB97M-V composition.

    Compiler primitive rules are wider than public molecular qualification.
    Compare resolved mathematics, not a user-provided selector or identifier.
    """
    return (
        isinstance(method_ir, MethodIR)
        and method_ir.semantic_payload()
        == resolve_method("WB97M-V", spin=method_ir.spin).semantic_payload()
    )


def wb97x_stationary_second_order_eligible(method_ir: MethodIR) -> bool:
    """Admit canonical physical-spin WB97X (RKS/UKS) without post-SCF dispersion.

    Matches the exact resolved MethodIR (HYB_GGA_XC_WB97X + SR/LR exchange at
    omega=3/10, sr=78853/500000, lr=1, no VV10) rather than display aliases.
    """
    return (
        isinstance(method_ir, MethodIR)
        and method_ir.spin in ("unpolarized", "polarized")
        and method_ir.semantic_payload()
        == resolve_method("WB97X", spin=method_ir.spin).semantic_payload()
    )


def gqc_rxn3c_stationary_second_order_eligible(method_ir: MethodIR) -> bool:
    """Admit canonical physical-spin GQC-Rxn-3c electronic graph (RKS/UKS).

    Matches the exact resolved GQC-RXN-3C-ELEC MethodIR (MGGA_X_GQC_RXN_3C +
    MGGA_C_GQC_RXN_3C + SR/LR exchange at omega=3/10, sr=1/10, lr=1, no VV10).
    Composite D4 + 1-SRB corrections are authenticated separately by the native
    CUDA Hessian owner or the CPU additive second-order composer.
    """
    if not isinstance(method_ir, MethodIR) or method_ir.spin not in (
        "unpolarized",
        "polarized",
    ):
        return False
    expected = resolve_method("GQC-RXN-3C-ELEC", spin=method_ir.spin).semantic_payload()
    if method_ir.semantic_payload() == expected:
        return True
    # Also accept the electronic projection that retains the bound ma-def2-SVP-pol basis.
    from dataclasses import replace as _dc_replace

    if method_ir.basis is not None:
        return _dc_replace(method_ir, basis=None).semantic_payload() == expected
    return False


def is_canonical_r2scan_rvv10(method_ir: MethodIR) -> bool:
    """Recognize the matched r²SCAN+rVV10 electronic model by its resolved graph."""
    return (
        isinstance(method_ir, MethodIR)
        and method_ir.semantic_payload()
        == resolve_method("R2SCAN+RVV10", spin=method_ir.spin).semantic_payload()
    )


def cuda_semilocal_stationary_second_order_eligible(method_ir: MethodIR) -> bool:
    """Match qualified native semilocal and full-range hybrid KS graphs.

    The caller must also check backend, precision, basis, and integral model.
    Noncanonical scales and corrections are excluded even if their SCF carrier
    happens to be admitted.
    """
    return isinstance(method_ir, MethodIR) and any(
        method_ir.semantic_payload()
        == resolve_method(name, spin=method_ir.spin).semantic_payload()
        for name in ("LDA_XC_PW", "PBE", "PBE0", "B3LYP")
    )


def cuda_pbe_range_stationary_second_order_eligible(method_ir: MethodIR) -> bool:
    """Match unscaled PBE plus explicit SR/LR HF at the same positive omega.

    Integral backends and strict FP64/order-3 grid admission remain contextual.
    This is not an alias for a named functional or for WB97M-V derivatives.
    """
    if not isinstance(method_ir, MethodIR) or method_ir.spin not in (
        "unpolarized",
        "polarized",
    ):
        return False
    try:
        plan = compile_ks_execution_plan(method_ir)
        pbe = compile_ks_execution_plan(resolve_method("PBE", spin=method_ir.spin))
    except (TypeError, ValueError, NotImplementedError):
        return False
    if (
        len(plan.exchange) != 2
        or plan.nonlocal_correlation is not None
        or plan.post_scf
        or plan.semilocal.semantic_payload() != pbe.semilocal.semantic_payload()
    ):
        return False
    terms = {term.operator: term for term in plan.exchange}
    if set(terms) != {"short-range", "long-range"}:
        return False
    short, long = terms["short-range"], terms["long-range"]
    return (
        0 < short.omega == long.omega
        and 0 <= short.coefficient <= 1
        and 0 <= long.coefficient <= 1
        and short.coefficient != long.coefficient
    )


def full_range_stationary_second_order_eligible(method_ir: MethodIR) -> bool:
    """Recognize qualified full-range RKS and B3LYP UKS graphs by mathematics.

    This is only the mathematical admission rule. The caller must also require
    CPU FP64, direct integrals and the qualified AO domain. Scalar ECPs require
    the separately qualified exact linked B3LYP graph; coefficient-variable
    compositions and PBE0 remain all-electron. Retain
    the independently checked PBE0/B3LYP semilocal compositions while allowing
    their full-range coefficient to vary within the physical hybrid interval.
    Other semilocal scales, spin layouts and additional primitives need their
    own complete molecular qualification rather than inheriting this rule.
    """
    if not isinstance(method_ir, MethodIR) or method_ir.spin not in (
        "unpolarized",
        "polarized",
    ):
        return False
    try:
        plan = compile_ks_execution_plan(method_ir)
    except (TypeError, ValueError, NotImplementedError):
        return False
    if (
        len(method_ir.primitives) != 2
        or len(plan.exchange) != 1
        or plan.exchange[0].operator != "full-range"
        or not 0 < plan.exchange[0].coefficient <= 1
        or plan.nonlocal_correlation is not None
        or plan.post_scf
    ):
        return False
    profiles = ("PBE0", "B3LYP") if method_ir.spin == "unpolarized" else ("B3LYP",)
    return any(
        plan.semilocal.semantic_payload()
        == compile_ks_execution_plan(
            resolve_method(profile, spin=method_ir.spin)
        ).semilocal.semantic_payload()
        for profile in profiles
    )


def cpu_semilocal_composite_second_order_eligible(
    method_ir: MethodIR, *, include_lda_pbe: bool = False
) -> bool:
    """Recognize canonical CPU semilocal KS graphs (r2SCAN, and LDA/PBE under DF) for composite Hessians."""
    if not isinstance(method_ir, MethodIR) or method_ir.spin not in (
        "unpolarized",
        "polarized",
    ):
        return False
    try:
        plan = compile_ks_execution_plan(method_ir)
    except (TypeError, ValueError, NotImplementedError):
        return False
    if (
        len(method_ir.primitives) != 1
        or plan.exchange
        or plan.nonlocal_correlation is not None
        or plan.post_scf
    ):
        return False
    profiles = ("LDA_XC_PW", "PBE", "R2SCAN") if include_lda_pbe else ("R2SCAN",)
    return any(
        plan.semilocal.semantic_payload()
        == compile_ks_execution_plan(
            resolve_method(profile, spin=method_ir.spin)
        ).semilocal.semantic_payload()
        for profile in profiles
    )


def uses_molecular_nonlocal_domain(method_ir: MethodIR) -> bool:
    """Return whether the composed KS graph uses the molecular nonlocal density policy."""
    try:
        return is_canonical_r2scan_rvv10(method_ir) or bool(
            _native_semilocal_record(method_ir)["molecular_nonlocal_domain"]
        )
    except (TypeError, ValueError, NotImplementedError):
        return False


def _record_components(record: typing.Mapping[str, typing.Any]) -> dict[str, Fraction]:
    return {name: Fraction(coefficient) for name, coefficient in record["components"]}


def _curated_semilocal_record(
    functional_spec: FunctionalSpec,
    *,
    plan: typing.Any = None,
    method_ir: MethodIR | None = None,
) -> typing.Mapping[str, typing.Any]:
    """Resolve one curated native lowerer from generated semantic metadata."""
    components = dict(functional_spec.components)
    for record in SEMILOCAL_FAMILIES:
        expected = _record_components(record)
        if record["coefficient_policy"] == "native-scales":
            if set(components) != set(expected):
                continue
        elif components != expected:
            continue
        # A zero registry omega denotes an omega-independent point program.
        # Exchange primitives still own and validate their own range parameter.
        # Nonzero semilocal omega, notably canonical B97M, must match exactly.
        expected_omega = Fraction(record["range_omega"])
        if expected_omega and functional_spec.range_omega != expected_omega:
            raise NotImplementedError(
                f"native {record['name']} lowerer requires canonical semilocal omega"
            )
        if plan is not None:
            policy = record["exchange_policy"]
            if (
                policy == "none"
                and (plan.exchange or plan.nonlocal_correlation is not None)
                and not is_canonical_r2scan_rvv10(method_ir)
            ):
                raise NotImplementedError("unsupported native KS semilocal composition")
            if policy == "canonical":
                if method_ir is None:
                    continue
                canonical = compile_ks_execution_plan(
                    resolve_method(record["canonical_method"], spin=method_ir.spin)
                )
                if (
                    plan.semilocal.semantic_payload()
                    != canonical.semilocal.semantic_payload()
                    or plan.exchange != canonical.exchange
                    or plan.nonlocal_correlation != canonical.nonlocal_correlation
                ):
                    raise NotImplementedError(
                        f"native {record['name']} lowerer requires canonical "
                        f"{record['canonical_method']} composition"
                    )
        return record
    raise NotImplementedError(
        "native KS semilocal primitive graph has no qualified lowerer"
    )


def _native_semilocal_record(method_ir: typing.Any) -> typing.Mapping[str, typing.Any]:
    if user_xc(method_ir):
        raise NotImplementedError("user XC is not a curated semilocal functional")
    if _is_pbe_d4_composition(method_ir):
        return _curated_semilocal_record(_native_pbe_d4_semilocal(method_ir))
    plan = _native_execution_plan(method_ir)
    host_range = find_host_range_point(plan)
    if host_range is not None:
        return {
            "code": host_range.code,
            "coefficient_policy": "exact",
            "scf_domain": HOST_RANGE_DOMAIN,
            "cpu_stationary_force_profiles": (),
            "molecular_nonlocal_domain": plan.nonlocal_correlation is not None,
            "stationary_ecp_gradient": False,
            "stationary_second_order": False,
        }
    if _is_screened_short_range_hse06_plan(plan):
        return {
            "code": 1,
            "coefficient_policy": "exact",
            "scf_domain": SCF_DOMAIN,
            "cpu_stationary_force_profiles": (),
            "molecular_nonlocal_domain": False,
            "stationary_ecp_gradient": False,
            "stationary_second_order": False,
        }
    return _curated_semilocal_record(
        plan.semilocal.functional, plan=plan, method_ir=method_ir
    )


def _native_semilocal_code(method_ir: typing.Any) -> int:
    """Return the stable curated/generated selector consumed by native KS execution."""
    if user_xc(method_ir):
        return USER_XC_FUNCTIONAL_CODE
    if not _is_pbe_d4_composition(method_ir):
        automatic_name = _automatic_semilocal_name(method_ir)
        if automatic_name is not None:
            return automatic_functional_code(automatic_name)
        split = _split_hybrid_record(method_ir)
        if split is not None:
            return int(split["functional_code"])
    return int(_native_semilocal_record(method_ir)["code"])


def ks_coefficients(method_ir: typing.Any) -> typing.Any:
    """Lower one supported MethodIR graph to explicit native X/C/K coefficients."""
    if not isinstance(method_ir, MethodIR):
        raise TypeError("KS coefficients require a resolved MethodIR")
    if user_xc(method_ir):
        return (1.0, 1.0, 0.0)
    plan = _native_execution_plan(method_ir)
    components = dict(plan.semilocal.functional.components)
    automatic_name = _automatic_semilocal_name(method_ir)
    split = _split_hybrid_record(method_ir)
    if automatic_name is not None or split is not None:
        exchange_scale = correlation_scale = Fraction(1)
    else:
        record = _native_semilocal_record(method_ir)
        if record["coefficient_policy"] == "native-scales":
            component_names = tuple(name for name, _ in record["components"])
            exchange_scale = components.get(component_names[0], Fraction(0))
            correlation_scale = components.get(component_names[1], Fraction(0))
        else:
            # Exact point programs own their internal component coefficients.
            # Native outer X/C scales stay unity.
            exchange_scale = correlation_scale = Fraction(1)
    fock_exchange = next(
        (
            term.fock_coefficient
            for term in plan.exchange
            if term.operator in ("short-range", "full-range")
        ),
        Fraction(0),
    )
    values = tuple(
        float(value) for value in (exchange_scale, correlation_scale, fock_exchange)
    )
    if (
        not all(math.isfinite(value) for value in values)
        or exchange_scale < 0
        or correlation_scale < 0
    ):
        raise NotImplementedError("native KS composition coefficients are invalid")
    return values


def ks_range_exchange_parameters(method_ir: typing.Any) -> typing.Any:
    """Return MethodIR-owned (short, long, omega) RSH parameters, if present."""
    if not isinstance(method_ir, MethodIR):
        raise TypeError("KS range exchange requires a resolved MethodIR")
    plan = compile_ks_execution_plan(method_ir)
    range_terms = tuple(
        term for term in plan.exchange if term.operator in ("short-range", "long-range")
    )
    if not range_terms:
        return None
    operators = {term.operator for term in range_terms}
    omegas = {term.omega for term in range_terms}
    if (
        len(range_terms) == 1
        and operators == {"short-range"}
        and _is_screened_short_range_hse06_plan(plan)
    ):
        (short,) = range_terms
        return float(short.coefficient), 0.0, float(short.omega)
    if (
        len(range_terms) == 1
        and operators == {"long-range"}
        and find_host_range_point(plan) is not None
    ):
        (long,) = range_terms
        return 0.0, float(long.coefficient), float(long.omega)
    if len(range_terms) != 2 or operators != {"short-range", "long-range"}:
        raise NotImplementedError(
            "native KS range separation requires one short- and one long-range exchange contribution"
        )
    if len(omegas) != 1:
        raise NotImplementedError(
            "native KS range-separated exchange requires one shared omega"
        )
    short = next(term for term in range_terms if term.operator == "short-range")
    long = next(term for term in range_terms if term.operator == "long-range")
    return float(short.coefficient), float(long.coefficient), float(short.omega)


def resolve_ks_method(method: typing.Any) -> typing.Any:
    """Resolve a public KS selector from the compiler-owned MethodIR catalog."""
    automatic = parse_automatic_libxc_selector(method)
    if automatic is not None:
        from generativeqc_compiler.method import resolve_bulk_ks

        name, spin = automatic
        resolution = resolve_bulk_ks(name, spin=spin, backend="cpu")
        return resolution.method, resolution.plan.semilocal.functional
    identifier, spin = _public_dft_binding(method)
    method_ir = resolve_method(identifier, spin=spin)
    if method_ir.spin != spin:
        raise RuntimeError("MethodIR spin disagrees with native KS XC catalog")
    return method_ir, _named_functional(method_ir, identifier)


def _catalog_graph_functional(method_ir: MethodIR) -> FunctionalSpec:
    """Project a default semilocal model without reopening the named registry."""
    semilocal = tuple(
        primitive
        for primitive in method_ir.primitives
        if isinstance(primitive, SemilocalXCPrimitive)
    )
    if len(semilocal) != 1:
        raise RuntimeError(
            "native KS catalog graph must contain exactly one semilocal primitive"
        )
    functional_spec = semilocal[0].functional
    if _is_pbe_d4_composition(method_ir):
        named_identifier = "PBE"
    elif len(method_ir.primitives) == 1 and method_ir.identifier in CATALOG:
        named_identifier = method_ir.identifier
    else:
        return functional_spec
    if len(functional_spec.components) != 2:
        return functional_spec

    component_roles = tuple(
        next(
            (part for part in component.split("_") if part in ("X", "C")),
            None,
        )
        for component, _ in functional_spec.components
    )
    if set(component_roles) != {"X", "C"}:
        return functional_spec

    # Catalog-backed named nodes serialize a generic FunctionalSpec identifier
    # and correlation-first components. Preserve the public identity using only
    # the authenticated graph's canonical identifier and component values.
    canonical_components = tuple(
        sorted(
            functional_spec.components,
            key=lambda item: (
                0
                if next(
                    (part for part in item[0].split("_") if part in ("X", "C")),
                    None,
                )
                == "X"
                else 1
            ),
        )
    )
    return replace(
        functional_spec,
        identifier=named_identifier,
        components=canonical_components,
    )


def _named_functional(method_ir: MethodIR, identifier: str) -> FunctionalSpec:
    """Project only the named default; user composition is validated separately."""
    spin = method_ir.spin
    # MethodIR is authoritative for scientific composition.  The native ABI
    # registry owns stable provider IDs only and is deliberately not a DFT
    # discovery whitelist.
    # Catalog-backed primitives retain their qualified native projection and
    # declaration identity. Discover them from the existing catalog, not a
    # second hand-maintained public-name or coefficient table.
    if identifier in CATALOG:
        # Reject unavailable post-SCF operators before the named-selector
        # consistency check, preserving the established capability exception.
        semilocal = _native_semilocal(method_ir)
        if len(method_ir.primitives) != 1:
            raise RuntimeError("MethodIR composition disagrees with native KS selector")
        runtime_functional = functional(identifier, spin=spin)
        if SemilocalXCPrimitive(semilocal).semantic_payload() != (
            SemilocalXCPrimitive(runtime_functional).semantic_payload()
        ):
            raise RuntimeError(
                "MethodIR semilocal node disagrees with native KS XC catalog"
            )
        return runtime_functional

    if _is_pbe_d4_composition(method_ir):
        return functional("PBE", spin=spin)

    electronic_projection = _dispersion_electronic_projection(method_ir)
    if electronic_projection is not None:
        semilocal = _native_semilocal(electronic_projection)
        ks_coefficients(electronic_projection)
        return semilocal

    semilocal = _native_semilocal(method_ir)
    ks_coefficients(method_ir)
    return semilocal


def public_dft_selectors() -> tuple[str, ...]:
    """Enumerate compiler-owned DFT selectors that pass current native lowerer gates."""
    selectors = set(NAMED_KS_ALIASES)
    # Ordinary aliases remain resolvable without duplicating catalog rows.
    identifiers = set(METHOD_CATALOG)
    identifiers.update(d4_composite_method_identifiers())
    for identifier in sorted(identifiers):
        if identifier.endswith(D4_METHOD_SUFFIX):
            stem = f"{identifier[: -len(D4_METHOD_SUFFIX)].lower()}-d4"
        else:
            stem = identifier.lower()
        for suffix in ("rks", "uks"):
            selector = f"{stem}-{suffix}"
            try:
                resolve_ks_method(selector)
                native_dft_carrier(selector)
            except (ValueError, NotImplementedError):
                continue
            selectors.add(selector)
    return tuple(sorted(selectors))


def native_dft_carrier_for_ir(method_ir: MethodIR) -> str:
    """Choose a provider carrier from the electronic ingredient contract."""
    if user_xc(method_ir):
        return "lda-uks" if method_ir.spin == "polarized" else "lda-rks"
    semilocal = _native_semilocal(method_ir)
    ks_coefficients(method_ir)
    return electronic_carrier(semilocal.ingredients, method_ir.spin)


def native_dft_carrier(method: typing.Any) -> str:
    """Return the stable native provider carrier for one compiler-resolved DFT selector."""
    method_ir, _ = resolve_ks_method(method)
    return _named_dft_carrier_for_ir(method_ir)


def _named_dft_carrier_for_ir(method_ir: MethodIR) -> str:
    """Retain the named selector's carrier after the total graph is resolved."""
    if _is_pbe_d4_composition(method_ir):
        return "pbe-d4-rks"
    electronic_projection = _dispersion_electronic_projection(method_ir)
    if electronic_projection is not None:
        return native_dft_carrier_for_ir(electronic_projection)
    return "pbe-uks" if method_ir.spin == "polarized" else "pbe-rks"


def _scf_domain_for_ir(method_ir: typing.Any) -> str:
    """Select the native work domain from the resolved, possibly renamed IR."""
    if user_xc(method_ir):
        return USER_XC_SCF_DOMAIN
    electronic_projection = _dispersion_electronic_projection(method_ir)
    if electronic_projection is not None:
        method_ir = electronic_projection
    automatic_name = _automatic_semilocal_name(method_ir)
    if automatic_name is not None:
        return automatic_scf_domain(automatic_name)
    if not _is_pbe_d4_composition(method_ir):
        split = _split_hybrid_record(method_ir)
        if split is not None:
            return SPLIT_HYBRID_SCF_DOMAIN
    return str(_native_semilocal_record(method_ir)["scf_domain"])


def scf_domain_for_method(method: typing.Any) -> str:
    """Return the exact native point domain for a public selector or resolved IR."""
    if isinstance(method, MethodIR):
        return _scf_domain_for_ir(method)
    method_ir, _ = resolve_ks_method(method)
    return _scf_domain_for_ir(method_ir)


def native_xc_functional_code(method: typing.Any) -> int:
    """Return the lowerer code selected from one public or automatic KS selector."""
    method_ir, _ = resolve_ks_method(method)
    electronic_projection = _dispersion_electronic_projection(method_ir)
    if electronic_projection is not None:
        method_ir = electronic_projection
    return _native_semilocal_code(method_ir)


def _validate_named_ks_functional(
    resolved: FunctionalSpec, expected: FunctionalSpec
) -> None:
    if (
        resolved.spin != expected.spin
        or resolved.version != expected.version
        or sorted(resolved.components) != sorted(expected.components)
        or resolved.exact_exchange != expected.exact_exchange
        or resolved.range_omega != expected.range_omega
        or resolved.long_range_exchange != expected.long_range_exchange
    ):
        raise NotImplementedError(
            "KS FunctionalSpec does not match the method's supported composition/spin"
        )


def resolve_ks_options(
    method: typing.Any,
    options: typing.Any = None,
    *,
    _named_graph: MethodIR | None = None,
    _named_policy: "NamedExecutionPolicy | None" = None,
    _preserve_named_declaration: bool = True,
) -> typing.Any:
    """Validate a MethodIR-resolved model before resource/native allocation."""
    if isinstance(options, KsOptions):
        custom_graph = options.composition or options._method_ir
        if user_xc(custom_graph):
            if (
                options.functional is not None
                or options.nonlocal_grid is not None
                or options._precision_budget is not None
                or options.scf_domain not in (SCF_DOMAIN, USER_XC_SCF_DOMAIN)
                or options.xc_schedule != "device_fused"
            ):
                raise NotImplementedError(
                    "unsupported user XC grid or execution policy"
                )
            result = replace(
                options,
                composition=custom_graph,
                grid=options.grid
                or GridPolicy(options.grid_accuracy).resolve(
                    native_dft_carrier_for_ir(custom_graph), derivative_order=0
                ),
                scf_domain=USER_XC_SCF_DOMAIN,
            )
            object.__setattr__(result, "_method_ir", custom_graph)
            return result
    if _named_graph is None:
        named_ir, expected = resolve_ks_method(method)
    else:
        named_ir = _named_graph
    options = KsOptions() if options is None else options
    if not isinstance(options, KsOptions):
        raise TypeError("ks_options must be KsOptions")

    native_named_ir = named_ir
    named_pbe_d4 = _is_pbe_d4_composition(named_ir)
    if not named_pbe_d4:
        electronic_projection = _dispersion_electronic_projection(named_ir)
        if electronic_projection is not None:
            native_named_ir = electronic_projection
    if _named_graph is not None:
        if _preserve_named_declaration and _automatic_libxc_prefix(method) is None:
            # The authenticated graph preserves its exact declaration identity.
            # Do not reopen the compiler's name catalog after native selection.
            expected = _catalog_graph_functional(named_ir)
        elif named_pbe_d4:
            expected = _native_pbe_d4_semilocal(named_ir)
        else:
            expected = _native_semilocal(native_named_ir)
            ks_coefficients(native_named_ir)
    method_ir = native_named_ir
    # Calculator passes its resolved options to resource planning. Keep that
    # graph authoritative: rebinding the descriptive selector loses custom K.
    composition = options.composition or options._method_ir
    if composition is not None:
        method_ir = composition
        if named_pbe_d4:
            if method_ir.identity != named_ir.identity:
                raise NotImplementedError(
                    "public PBE-D4 requires the pinned named MethodIR without parameter overrides"
                )
            selected = _native_pbe_d4_semilocal(method_ir)
        else:
            selected = _native_semilocal(method_ir)
        if (
            _named_graph is None
            and parse_automatic_libxc_selector(method) is not None
            and SemilocalXCPrimitive(selected).semantic_payload()
            != SemilocalXCPrimitive(expected).semantic_payload()
        ):
            raise NotImplementedError(
                "automatic Libxc selector disagrees with its exact component/spin"
            )
        # The native selector chooses only the ingredient/spin family; all
        # scientific coefficients remain explicit in the supplied MethodIR.
        if (
            method_ir.spin != named_ir.spin
            or selected.spin != expected.spin
            or selected.ingredients != expected.ingredients
        ):
            raise NotImplementedError(
                "KS composition/spin disagrees with native family selector"
            )
        if not named_pbe_d4:
            ks_coefficients(method_ir)
        # Preserve the independent catalog projection's declaration order and
        # identity when options have already been resolved.
        resolved = selected if options.functional is None else options.functional
        # A resolved option can retain the graph's exact functional object.
        # Comparing that object with itself would serialize and hash the same
        # upstream provenance twice. Distinct objects still need the complete
        # semantic comparison; no identity cache survives a resolution call.
        if resolved is not selected and SemilocalXCPrimitive(
            resolved
        ).semantic_payload() != (SemilocalXCPrimitive(selected).semantic_payload()):
            raise ValueError("resolved KS functional disagrees with its MethodIR")
    else:
        resolved = expected if options.functional is None else options.functional
        _validate_named_ks_functional(resolved, expected)

    grid = options.grid
    nonlocal_grid = options.nonlocal_grid
    if _named_policy is not None:
        if grid is None:
            grid = GridSpec.treutler(_named_policy.xc_level)
        if nonlocal_grid is None and _named_policy.vv10_level >= 0:
            nonlocal_grid = GridSpec.treutler(_named_policy.vv10_level)
        domain = _named_policy.scf_domain
    else:
        if grid is None:
            grid = GridPolicy(options.grid_accuracy).resolve(method, derivative_order=0)
        if (
            nonlocal_grid is None
            and grid.version == 4
            and grid.level != 3
            and compile_ks_execution_plan(method_ir).nonlocal_correlation is not None
        ):
            # GPU4PySCF configures XC and nonlocal grids independently. Retain
            # the level-3 VV10 default for a different Treutler XC level.
            # Explicit tensor grids preserve their established shared path.
            nonlocal_grid = GridSpec.treutler(3)
        domain = _scf_domain_for_ir(method_ir)
    if options.scf_domain not in (SCF_DOMAIN, domain):
        raise NotImplementedError(
            "KS tail/spin domain does not match the selected method"
        )
    result = replace(
        options,
        functional=resolved,
        composition=None,
        grid=grid,
        nonlocal_grid=nonlocal_grid,
        scf_domain=domain,
    )
    object.__setattr__(result, "_method_ir", method_ir)
    if _named_policy is not None:
        object.__setattr__(
            result, "_named_has_nonlocal", _named_policy.has_nonlocal_correlation
        )
    if isinstance(method, str):
        object.__setattr__(result, "_resolved_selector", method)
    return result


def profiled_ks_selection(
    options: KsOptions | None,
    diagnostics: dict[str, typing.Any],
    systems: typing.Any,
    *,
    charges: typing.Any,
    multiplicities: typing.Any,
    selection_context: str | None = None,
) -> ProfiledKsSelection:
    """Resolve one exact local DFT09 winner and retain qualification provenance."""

    if (
        options is None
        or options.uses_host_xc_schedule
        or options.tile_points is not None
        or diagnostics.get("source") != "local"
    ):
        return ProfiledKsSelection(options)
    target = diagnostics.get("target")
    if not isinstance(target, dict):
        return ProfiledKsSelection(options)
    device = target.get("device")
    source_identity = target.get("source_identity")
    if (
        not isinstance(device, dict)
        or type(device.get("major")) is not int
        or type(device.get("minor")) is not int
        or not isinstance(source_identity, str)
        or not source_identity
    ):
        return ProfiledKsSelection(options)

    from generativeqc_compiler.dft.xc_schedule import (
        grid_xc_schedule,
        molecular_grid_xc_workload,
    )

    from .profiles import select_dft_schedule

    selected = []
    architecture = f"sm_{device['major']}{device['minor']}"
    for atoms, charge, multiplicity in zip(
        systems, charges, multiplicities, strict=True
    ):
        workload = molecular_grid_xc_workload(
            architecture=architecture,
            functional=options.functional,
            atoms=atoms,
            grid_spec=options.grid,
            charge=charge,
            multiplicity=multiplicity,
            source_identity=source_identity,
            screening_identity=None,
            observable="potential",
            density_route="density_matrix",
        )
        payload = select_dft_schedule(
            diagnostics, workload.to_payload(), selection_context=selection_context
        )
        if payload is None:
            return ProfiledKsSelection(options)
        schedule = grid_xc_schedule(payload)
        if schedule.point_tile is None:
            raise ValueError("local DFT schedule winner must resolve its point tile")
        selected.append(schedule)
    if not selected or any(item != selected[0] for item in selected[1:]):
        return ProfiledKsSelection(options)

    winner = selected[0]
    result = replace(
        options,
        xc_schedule=winner.name,
        tile_points=winner.point_tile,
    )
    object.__setattr__(result, "_method_ir", options._method_ir)
    return ProfiledKsSelection(result, exact_profile_match=True)


def profiled_ks_options(
    options: KsOptions | None,
    diagnostics: dict[str, typing.Any],
    systems: typing.Any,
    *,
    charges: typing.Any,
    multiplicities: typing.Any,
) -> KsOptions | None:
    """Apply one exact local DFT09 winner to a batch, otherwise preserve the portable plan."""

    return profiled_ks_selection(
        options,
        diagnostics,
        systems,
        charges=charges,
        multiplicities=multiplicities,
    ).options


def native_ks_options(
    options: typing.Any,
    *,
    library: typing.Any = None,
    backend: int = 0,
    cpu_ao_cache_bytes: int | None = None,
) -> typing.Any:
    """Lower one compiler KS execution plan into the current semantic C ABI.

    Already-selected libraries own compiled exact-identity catalog programs.
    Custom/noncatalog graphs and library-free metadata retain explicit compiler
    lowering. Missing selected plan support or native refusal never retries it.
    """
    import ctypes

    from . import _native

    if options.exchange_provider is not None and cpu_ao_cache_bytes is not None:
        raise ValueError("an explicit exchange provider cannot use a CPU AO cache")

    grid = options.grid
    if grid is None:
        raise ValueError("native KS options require a resolved GridSpec")
    radii = None
    if grid.element_radii:
        fill = 0.0 if grid.version >= 2 else 1.0
        radii = (ctypes.c_double * 119)(*[fill] * 119)
        for z, radius in grid.element_radii:
            radii[z] = radius

    domain = options.scf_domain.encode("ascii")
    has_nonlocal = options.has_nonlocal_correlation
    if options.nonlocal_grid is not None and not has_nonlocal:
        raise ValueError("nonlocal_grid requires a nonlocal correlation term")
    split_grid = options.has_separate_nonlocal_grid
    nonlocal_descriptor = None
    if split_grid:
        if library is not None:
            try:
                query = library.generativeqc_ks_nonlocal_grid_version_v1
            except AttributeError as error:
                raise NotImplementedError(
                    "native library lacks independent VV10 grids"
                ) from error
            query.argtypes, query.restype = [], ctypes.c_uint32
            if query() != 1:
                raise NotImplementedError(
                    "unsupported native independent-grid transport"
                )
        nonlocal_spec = options.nonlocal_grid
        nonlocal_radii = None
        if nonlocal_spec.element_radii:
            fill = 0.0 if nonlocal_spec.version >= 2 else 1.0
            nonlocal_radii = (ctypes.c_double * 119)(*[fill] * 119)
            for atomic_number, radius in nonlocal_spec.element_radii:
                nonlocal_radii[atomic_number] = radius
        nonlocal_descriptor = _native.KsOptionsDescriptor(
            struct_size=ctypes.sizeof(_native.KsOptionsDescriptor),
            abi_version=_native.ABI_VERSION,
            scf_domain=domain,
            grid_version=nonlocal_spec.version,
            radial_points=nonlocal_spec.radial_points,
            angular_polar=nonlocal_spec.angular_polar,
            angular_azimuth=nonlocal_spec.angular_azimuth,
            partition_iterations=nonlocal_spec.partition_iterations,
            coincident_tolerance=nonlocal_spec.coincident_tolerance,
            tile_points=options.tile_points or 0,
            force_tile_points=options.force_tile_points or 0,
            element_radii=nonlocal_radii,
            element_radius_count=119 if nonlocal_radii is not None else 0,
            xc_execution_schedule=_native.XC_EXECUTION_DEVICE_FUSED
            if options.xc_schedule == "device_fused"
            else _native.XC_EXECUTION_HOST_UNFUSED,
        )
        nonlocal_descriptor._radii_owner = nonlocal_radii

    def bind_execution_controls(descriptor: typing.Any) -> None:
        """Bind explicit capacity and retain the optional grid through prepare."""
        if nonlocal_descriptor is not None:
            descriptor.nonlocal_grid_version = 1
            descriptor.nonlocal_grid = ctypes.pointer(nonlocal_descriptor)
            descriptor._nonlocal_grid_owner = nonlocal_descriptor

        if cpu_ao_cache_bytes is not None:
            descriptor.ao_cache_bytes = cpu_ao_cache_bytes

    descriptor_type = (
        _native.ExchangeProviderKsOptionsDescriptor
        if options.exchange_provider is not None
        else _native.CpuAoCacheKsOptionsDescriptor
        if cpu_ao_cache_bytes is not None
        else _native.NonlocalGridKsOptionsDescriptor
        if split_grid
        else _native.ApplicationPrecisionKsOptionsDescriptor
        if options._precision_budget is not None
        else _native.KsOptionsDescriptor
    )
    descriptor = descriptor_type(
        struct_size=ctypes.sizeof(descriptor_type),
        abi_version=_native.ABI_VERSION,
        scf_domain=domain,
        grid_version=grid.version,
        radial_points=grid.radial_points,
        angular_polar=grid.angular_polar,
        angular_azimuth=grid.angular_azimuth,
        partition_iterations=grid.partition_iterations,
        coincident_tolerance=grid.coincident_tolerance,
        tile_points=options.tile_points or 0,
        force_tile_points=options.force_tile_points or 0,
        element_radii=radii,
        element_radius_count=119 if radii is not None else 0,
        xc_execution_schedule=_native.XC_EXECUTION_DEVICE_FUSED
        if options.xc_schedule == "device_fused"
        else _native.XC_EXECUTION_HOST_UNFUSED,
        nonlocal_maximum_bytes=(
            options.nonlocal_memory_budget_bytes if has_nonlocal else 0
        ),
    )
    descriptor._domain_owner = domain
    descriptor._radii_owner = radii
    if options.exchange_provider == "cosx-v1":
        descriptor.exchange_provider = 1
    bind_execution_controls(descriptor)
    if options._precision_budget is not None:
        descriptor.application_energy_budget = options._precision_budget[0]
        descriptor.application_max_force_budget = options._precision_budget[1]
        descriptor.application_rms_force_budget = options._precision_budget[2]
    if user_xc(options.method_ir):
        descriptor.spin_channels = 2 if options.method_ir.spin == "polarized" else 1
        if descriptor_type is not _native.KsOptionsDescriptor:
            prefix = _native.KsOptionsDescriptor.from_buffer(descriptor)
            prefix._extension_owner = descriptor
            return prefix
        return descriptor
    from ._ks_catalog_native import select_catalog_plan

    if select_catalog_plan(library, options.method_ir, backend, descriptor):
        if descriptor_type is not _native.KsOptionsDescriptor:
            prefix = _native.KsOptionsDescriptor.from_buffer(descriptor)
            prefix._extension_owner = descriptor
            return prefix
        return descriptor

    if _is_pbe_d4_composition(options.method_ir):
        semilocal = typing.cast("SemilocalXCPrimitive", options.method_ir.primitives[0])
        exchange = ()
        nonlocal_primitive = None
    else:
        plan = _native_execution_plan(options.method_ir)
        semilocal = plan.semilocal
        exchange = plan.exchange
        nonlocal_primitive = plan.nonlocal_correlation

    component_ids = tuple(
        name.encode("ascii") for name, _ in semilocal.functional.components
    )
    component_type = _native.KsSemilocalComponentDescriptor * len(component_ids)
    components = component_type(
        *(
            _native.KsSemilocalComponentDescriptor(component_id, float(coefficient))
            for component_id, (_, coefficient) in zip(
                component_ids, semilocal.functional.components, strict=True
            )
        )
    )

    operators = {
        "full-range": _native.KS_EXCHANGE_FULL_RANGE,
        "short-range": _native.KS_EXCHANGE_SHORT_RANGE,
        "long-range": _native.KS_EXCHANGE_LONG_RANGE,
    }
    exchange_type = _native.KsExchangeTermDescriptor * len(exchange)
    exchange_terms = exchange_type(
        *(
            _native.KsExchangeTermDescriptor(
                operators[term.operator],
                float(term.coefficient),
                float(term.omega),
                float(term.fock_coefficient),
            )
            for term in exchange
        )
    )

    variants = {"vv10": _native.NONLOCAL_VV10, "rvv10": _native.NONLOCAL_RVV10}
    if nonlocal_primitive is not None:
        try:
            nonlocal_variant = variants[nonlocal_primitive.spec.variant]
        except KeyError as error:
            raise NotImplementedError(
                f"unsupported native nonlocal variant {nonlocal_primitive.spec.variant!r}"
            ) from error
        nonlocal_b = float(nonlocal_primitive.spec.b)
        nonlocal_c = float(nonlocal_primitive.spec.c)
        nonlocal_coefficient = float(nonlocal_primitive.coefficient)
    else:
        nonlocal_variant = 0
        nonlocal_b = nonlocal_c = nonlocal_coefficient = 0.0

    descriptor = descriptor_type(
        ctypes.sizeof(descriptor_type),
        _native.ABI_VERSION,
        domain,
        grid.version,
        grid.radial_points,
        grid.angular_polar,
        grid.angular_azimuth,
        grid.partition_iterations,
        grid.coincident_tolerance,
        options.tile_points or 0,
        radii,
        119 if radii is not None else 0,
        _native.XC_EXECUTION_DEVICE_FUSED
        if options.xc_schedule == "device_fused"
        else _native.XC_EXECUTION_HOST_UNFUSED,
        1 if options.method_ir.spin == "unpolarized" else 2,
        components,
        len(components),
        float(semilocal.functional.range_omega),
        exchange_terms if exchange_terms else None,
        len(exchange_terms),
        1 if nonlocal_primitive is not None else 0,
        nonlocal_variant,
        nonlocal_b,
        nonlocal_c,
        nonlocal_coefficient,
        options.nonlocal_memory_budget_bytes if nonlocal_primitive is not None else 0,
        options.force_tile_points or 0,
        *(options._precision_budget or ((0.0, 0.0, 0.0) if split_grid else ())),
    )
    # ctypes pointer fields do not own their pointees.  Retain every borrowed
    # object for exactly as long as the short-lived descriptor is alive.
    descriptor._domain_owner = domain
    descriptor._component_ids_owner = component_ids
    descriptor._components_owner = components
    descriptor._exchange_owner = exchange_terms
    descriptor._radii_owner = radii
    bind_execution_controls(descriptor)
    if descriptor_type is not _native.KsOptionsDescriptor:
        prefix = _native.KsOptionsDescriptor.from_buffer(descriptor)
        prefix._extension_owner = descriptor
        return prefix
    return descriptor
