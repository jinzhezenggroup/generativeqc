"""Method-oriented Python API for native mean-field calculations."""

from __future__ import annotations

import ctypes
import hashlib
import os
import typing
from contextlib import nullcontext
from dataclasses import replace
from functools import cache
from typing import TYPE_CHECKING

import numpy as np

from . import _generated_methods as _method_manifest
from . import _model_resolution, _native
from ._api_types import (
    Atom,
    CcSinglesDiagnostic,  # noqa: F401 - public diagnostic record re-export
    CorrelationResult,  # noqa: F401 - legacy public import path
    MethodCapabilities,
    Primitive,  # noqa: F401 - re-exported by generativeqc public facade
    Result,
    Shell,
)
from ._calculator_execution import _CalculatorExecutionMixin
from ._calculator_native import _CalculatorNativeMixin
from ._calculator_resources import _CalculatorResourcesMixin
from ._method_native import capabilities as _native_method_capabilities
from ._model_resolution import (
    ModelResolutionInput,
    resolve_model_identity,
)
from ._model_resolution import (
    snapshot_basis as _snapshot_basis,
)
from .accuracy import ResolvedModel, TargetAccuracy
from .basis import BasisSet
from .basis_capabilities import (
    basis_capability,
    require_basis,  # noqa: F401 - monkeypatch/audit seam on calculator module
)
from .initial_guess import InitialGuessSpec

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence
    from pathlib import Path

    from .host_resources import HostResources
    from .orbital_stability import StabilityCheckOptions, StabilityReport
    from .periodic import Cell, KPointSampling, OccupationMetadata
    from .spin_roots import SpinRootPolicy, SpinRootResult

from ._calculator_execution import _UNSET


def _scf_grid_fingerprint(grid: typing.Any) -> str:
    """Hash exact quadrature contents independently of its native owner lease.

    Point/weight FP64 and owner i32 buffers use little-endian C order, framed by
    the point count and a schema tag. Chunking bounds conversion scratch rather
    than materializing another complete quadrature just for provenance.
    """
    digest = hashlib.sha256(b"generativeqc.scf-grid-v1\0")
    digest.update(str(len(grid.points)).encode("ascii") + b"\0")
    for values, dtype in (
        (grid.points, "<f8"),
        (grid.weights, "<f8"),
        (grid.owners, "<i4"),
    ):
        for start in range(0, len(values), 32768):
            digest.update(
                np.asarray(values[start : start + 32768], dtype=dtype).tobytes(
                    order="C"
                )
            )
    return digest.hexdigest()


def _cuda_r2scan_stationary_catalog_matches(
    library: typing.Any, graph: typing.Any, electronic: typing.Any
) -> tuple[bool, bool]:
    """Match canonical R2SCAN graphs by their selected CUDA catalog identity.

    MethodIR identity hashes the full semantic payload, including spin and any
    composite corrections. The RKS composite keeps its established unsuffixed
    selector; selected libraries must authenticate the catalog identity.
    """
    from ._named_ks import matches_catalog_method

    def matches(candidate: typing.Any, selector_root: str, legacy_name: str) -> bool:
        if selector_root == "r2scan-3c":
            selector = "r2scan-3c-uks" if candidate.spin == "polarized" else "r2scan-3c"
        else:
            spin_suffix = "uks" if candidate.spin == "polarized" else "rks"
            selector = f"{selector_root}-{spin_suffix}"
        return matches_catalog_method(
            library,
            candidate,
            selector,
            _native.BACKEND_CUDA,
            legacy_identifier=legacy_name,
        )

    canonical_r2scan = matches(electronic, "r2scan", "R2SCAN")
    canonical_composite = graph.identifier.casefold() == "r2scan-3c" and matches(
        graph, "r2scan-3c", "R2SCAN-3c"
    )
    return canonical_r2scan, canonical_composite


_METHODS = _method_manifest.METHOD_NAME_TO_ID
_COMPOSITE_METHOD_ALIASES = _method_manifest.COMPOSITE_METHOD_ALIASES
_HF_METHODS = _method_manifest.HF_METHOD_IDS
_COUPLED_CLUSTER_METHODS = frozenset(
    (
        _native.METHOD_RCCSD,
        _native.METHOD_RCCSD_T,
        _native.METHOD_DF_RCCSD_T,
        _native.METHOD_UCCSD,
        _native.METHOD_UCCSD_T,
    )
)
_CORRELATED_METHODS = frozenset(
    (_native.METHOD_MP2, _native.METHOD_UMP2, *_COUPLED_CLUSTER_METHODS)
)


def _automatic_libxc_transport(required_ingredients: tuple[str, ...], spin: str) -> str:
    """Select only the native ingredient/spin provider for automatic Libxc."""
    family = {
        ("rho",): "lda",
        ("rho", "sigma"): "pbe",
        ("rho", "sigma", "tau"): "r2scan",
    }.get(required_ingredients)
    if family is None:
        raise NotImplementedError(
            f"automatic Libxc ingredients are unsupported: {required_ingredients!r}"
        )
    suffix = "uks" if spin == "polarized" else "rks"
    return f"{family}-{suffix}"


# Private aliases retain long-standing benchmark/tool imports while the actual
# implementations live behind the model-resolution owner.
_basis_pack = _model_resolution._basis_pack
_named_basis_record = _model_resolution._named_basis_record
_named_basis_shells = _model_resolution._named_basis_shells


@cache
def method_capabilities(method: str) -> MethodCapabilities:
    """Query the backend-neutral native registry without preparing a calculation.

    Return a cached capability record for the selector; unknown names raise
    ValueError and native loading/query errors propagate. This may load the
    native library but does not prove device availability or per-system
    admission. Use ``Calculator.capabilities`` for the selected context.
    See :ref:`python-calculation-backends`."""

    canonical = method.lower()
    from .ks import parse_automatic_libxc_selector

    library = _native.load_library()
    automatic = parse_automatic_libxc_selector(method, native_library=library)
    if automatic is not None:
        from generativeqc_compiler.method import resolve_bulk_ks

        name, spin = automatic
        resolution = resolve_bulk_ks(name, spin=spin, backend="cpu")
        transport = _automatic_libxc_transport(resolution.required_ingredients, spin)
        native = method_capabilities(transport)
        return replace(
            native,
            method=canonical,
            supported_properties=frozenset({"energy"}),
        )
    method_id = _METHODS.get(canonical)
    if method_id is None:
        from ._named_ks import registry_carrier
        from .ks import _named_catalog_selector

        method_id = registry_carrier(library, _named_catalog_selector(canonical))
    if method_id is None:
        # A real catalog miss retains explicit compiler discovery for graphs
        # outside the native registry projection.
        from .ks import native_dft_carrier

        try:
            carrier = native_dft_carrier(canonical)
        except ValueError as error:
            raise ValueError(f"unknown method {method!r}") from error
        method_id = _METHODS[carrier]
    return _native_method_capabilities(library, canonical, method_id)


_MAX_FROZEN_CORE = 0xFFFFFFFF  # Matches native c_uint32 descriptor field.


def _validate_frozen_core(value: object) -> int:
    """Validate that ccsd_frozen_core fits the native uint32 descriptor field."""
    if type(value) is not int or value < 0 or value > _MAX_FROZEN_CORE:
        raise ValueError(
            f"ccsd_frozen_core must be an integer in [0, {_MAX_FROZEN_CORE}]"
        )
    return value


def _canonical_periodic_pbe0_ir(method_ir: typing.Any) -> bool:
    """Return True only when ``method_ir`` is canonical full-range PBE0 (0.25 EXX + 0.75 PBE-X + 1.0 PBE-C)."""
    from fractions import Fraction

    from generativeqc_compiler.method.spec import (
        FULL_RANGE,
        ExactExchangePrimitive,
        SemilocalXCPrimitive,
    )

    if (
        method_ir.identifier != "PBE0"
        or method_ir.spin not in ("unpolarized", "polarized")
        or len(method_ir.primitives) != 2
    ):
        return False
    exx_terms = [
        p for p in method_ir.primitives if isinstance(p, ExactExchangePrimitive)
    ]
    sl_terms = [p for p in method_ir.primitives if isinstance(p, SemilocalXCPrimitive)]
    if len(exx_terms) != 1 or len(sl_terms) != 1:
        return False
    exx = exx_terms[0]
    if exx.operator != FULL_RANGE or exx.coefficient != Fraction(1, 4):
        return False
    func = sl_terms[0].functional
    if (
        func.range_omega != 0
        or func.exact_exchange != 0
        or func.long_range_exchange != 0
    ):
        return False
    comps = dict(func.components)
    return (
        len(comps) == 2
        and comps.get("GGA_X_PBE") == Fraction(3, 4)
        and comps.get("GGA_C_PBE") == Fraction(1, 1)
    )


def _canonical_periodic_hse06_ir(method_ir: typing.Any) -> bool:
    """Return True when ``method_ir`` is screened short-range HSE06 (0.25 SR-EXX(omega) + screened PBE exchange + GGA_C_PBE)."""
    from fractions import Fraction

    from generativeqc_compiler.method.spec import (
        SHORT_RANGE,
        RangeSeparatedExchangePrimitive,
        SemilocalXCPrimitive,
    )

    if (
        method_ir.spin not in ("unpolarized", "polarized")
        or len(method_ir.primitives) != 2
    ):
        return False
    rsh_terms = [
        p
        for p in method_ir.primitives
        if isinstance(p, RangeSeparatedExchangePrimitive)
    ]
    sl_terms = [p for p in method_ir.primitives if isinstance(p, SemilocalXCPrimitive)]
    if len(rsh_terms) != 1 or len(sl_terms) != 1:
        return False
    exx = rsh_terms[0]
    if (
        exx.operator != SHORT_RANGE
        or exx.coefficient != Fraction(1, 4)
        or not (exx.omega > 0)
    ):
        return False
    func = sl_terms[0].functional
    if (
        func.range_omega != exx.omega
        or func.exact_exchange != 0
        or func.long_range_exchange != 0
    ):
        return False
    comps = dict(func.components)
    return (
        len(comps) == 3
        and comps.get("GGA_X_WPBEH_0") == Fraction(1, 1)
        and comps.get("GGA_X_WPBEH") == Fraction(-1, 4)
        and comps.get("GGA_C_PBE") == Fraction(1, 1)
    )


class Calculator(
    _CalculatorExecutionMixin,
    _CalculatorNativeMixin,
    _CalculatorResourcesMixin,
):
    """Prepare a context-admitted native electronic-structure calculation.

    Atoms use Bohr coordinates; energies use Hartree and forces Hartree/Bohr.
    Select method, basis, backend, precision and resource options once, then
    inspect ``capabilities`` before requesting properties. Selector discovery
    alone is not a promise that every method/basis/device combination executes.

    For supported direct FP64 CPU named KS methods, a positive
    ``cpu_packed_eri_maximum_bytes`` caps the total retained packed ERI value
    arrays in one prepared batch. It does not cap process memory or derivative
    scratch. An insufficient cap raises an error; zero leaves the default source.

    Calls are synchronous. Retained single-point workspace can be released with
    ``clear_cache``; prepared batches own separate resources. Keep configuration
    fixed during use and use independent plans for concurrent callers.
    See :ref:`python-calculation-values`, :ref:`python-calculation-errors`,
    :ref:`python-calculation-ownership` and :ref:`python-calculation-backends`."""

    def __init__(
        self,
        method: typing.Any = "rhf",
        basis: str | Path | BasisSet | Sequence[Shell] | None = None,
        device: str = "cpu",
        device_id: int = 0,
        basis_representation: str | None = None,
        *,
        density_fitting: str | bool = "none",
        auxiliary_basis: str | Path | BasisSet | Sequence[Shell] | None = None,
        correlation_auxiliary_basis: str
        | Path
        | BasisSet
        | Sequence[Shell]
        | None = None,
        density_fitting_relative_threshold: float = 1.0e-10,
        density_fitting_memory_budget_bytes: int = 0,
        correlation_memory_budget_bytes: int = 0,
        mp2_denominator_threshold: float = 1e-10,
        ccsd_max_iterations: int = 100,
        ccsd_diis_history: int = 6,
        ccsd_energy_tolerance: float = 1e-11,
        ccsd_residual_tolerance: float = 1e-9,
        ccsd_denominator_threshold: float = 1e-10,
        ccsd_damping: float = 0.0,
        ccsd_level_shift: float = 0.0,
        ccsd_frozen_core: int = 0,
        frozen_core: int | bool | str | None = None,
        max_iterations: int = 100,
        energy_tolerance: float | None = None,
        density_tolerance: float | None = None,
        diis_history: int = 8,
        screening_tolerance: float | None = None,
        precision: str = "fp64",
        target_accuracy: TargetAccuracy | None = None,
        resource_budget: typing.Any = None,
        provider_initialization: typing.Any = None,
        ks_options: typing.Any = None,
        initial_guess: InitialGuessSpec | typing.Literal["auto"] | None = "auto",
        stability_check: bool | str | StabilityCheckOptions | None = None,
        dispersion_memory_budget_bytes: int = 256 * 1024 * 1024,
        cpu_packed_eri_maximum_bytes: int = 0,
        _application_precision_budget: typing.Any = None,
        _correlation_convergence_budget: typing.Any = None,
        _correlation_preconvergence: str | None = None,
        _execution_selector: typing.Callable[..., None] | None = None,
        _selected_library: typing.Any = None,
    ) -> None:
        """Create a calculator, optionally selecting CPU or CUDA DF.

        ``density_fitting_memory_budget_bytes`` is a device-workspace hint for
        CUDA DF.  Positive values select smaller auxiliary tiles (and stream
        transformed three-center values when needed); zero uses the backend's
        default policy. Energy-only DF uses the whole positive value allowance;
        force calls reserve half for response and rebuild cached value storage
        when needed. The preparation preflight also bounds its host copies.
        Use ``resource_budget`` for the composed whole-calculation inventory.

        ``target_accuracy`` requests observable diagnostics independently of
        iteration convergence. Until an explicit audit/estimator is attached,
        successful results report ``unverified`` and numerical defaults remain
        unchanged. It never certifies an error from ``energy_tolerance``.

        Omitted SCF controls resolve to energy/density tolerances 1e-9/1e-5
        on every HF/KS backend, spin, model and grid. SCC retains its separate
        1e-10/1e-8 defaults. The SCF energy tolerance matches
        GPU4PySCF's default conv_tol; density is an additional native condition,
        not GPU4PySCF's MO-gradient norm. Canonical CUDA WB97M-V uses energy plus
        physical MO-gradient convergence; its density control still bounds final
        canonical proof. Stricter post-HF reference and physical final-state gates
        remain mandatory. A library without the
        required native default-controls query must be updated. Explicit
        values are preserved. Convergence controls are solver conditions, not
        observable-error bounds; see the application precision guide.

        ``initial_guess="auto"`` selects native Modified Huckel for FP64
        all-electron H-Ar restricted CPU/CUDA HF/KS cold starts, including DF.
        CPU batches select per system, falling back to Hcore for ineligible
        systems. In CUDA batches, any ineligible system keeps the batch on Hcore.
        Automatic selection requires ``generativeqc_initial_guess_default_kind_v1``;
        if the native library lacks that query, it raises ``NotImplementedError``.
        Explicit ``None`` selects Hcore without querying the policy; existing
        densities always take precedence.

        ``method`` may be a native selector string, any compiler MethodIR
        name exposed as ``<name>-rks`` / ``<name>-uks`` when its native
        primitive lowerers are qualified, an automatic semilocal Libxc selector
        (``libxc:NAME``, ``libxc-rks:NAME``, or ``libxc-uks:NAME``), the
        public ``r2scan-3c[-rks|-uks]`` composite selectors, parameterized
        ``<method>-d4-rks/uks`` selectors whose electronic lowerers are
        qualified, a spin-explicit PBE-family MethodIR with one production
        D3(BJ) correction, or the canonical r2SCAN-3c MethodIR. Automatic Libxc
        selectors use CPU FP64 structural admission plus the explicit negative
        blacklist. Direct all-electron s/p/d contexts additionally support
        explicitly requested bounded analytic forces; energy remains the default.
        The composite forms bind the exact def2-mTZVPP basis
        and compose r2SCAN + D4 + gCP without a named native scientific driver.
        ``ks_options`` snapshots the electronic composition, GridSpec and XC
        tile schedule. ``dispersion_memory_budget_bytes`` independently bounds
        the retained correction owner. Admitted complete native D3/D4 programs
        contribute their retained host/device capacity to the global ResourceBudget,
        including the native gCP inventory for canonical CUDA r2SCAN-3c.
        """
        self._validate_common_init_options(
            method=method,
            device=device,
            density_fitting=density_fitting,
            auxiliary_basis=auxiliary_basis,
            correlation_auxiliary_basis=correlation_auxiliary_basis,
            ks_options=ks_options,
            target_accuracy=target_accuracy,
            resource_budget=resource_budget,
            provider_initialization=provider_initialization,
            initial_guess=initial_guess,
            stability_check=stability_check,
            dispersion_memory_budget_bytes=dispersion_memory_budget_bytes,
            cpu_packed_eri_maximum_bytes=cpu_packed_eri_maximum_bytes,
        )
        requested_ks_options = ks_options
        method_ctx = self._resolve_method_input(
            method=method,
            device=device,
            device_id=device_id,
            density_fitting=density_fitting,
            auxiliary_basis=auxiliary_basis,
            precision=precision,
            initial_guess=initial_guess,
            resource_budget=resource_budget,
            cpu_packed_eri_maximum_bytes=cpu_packed_eri_maximum_bytes,
            ks_options=ks_options,
            selected_library=_selected_library,
        )
        method = method_ctx["method"]
        ks_options = method_ctx["ks_options"]
        selected_library = method_ctx["selected_library"]
        canonical_method = method_ctx["canonical_method"]
        discovered_native_graph = method_ctx["discovered_native_graph"]
        named_model = method_ctx["named_model"]
        supplied_method_ir = method_ctx["supplied_method_ir"]
        automatic_libxc_resolution = method_ctx["automatic_libxc_resolution"]
        automatic_libxc_public_name = method_ctx["automatic_libxc_public_name"]
        discovered_method_name = method_ctx["discovered_method_name"]
        method_id = method_ctx["method_id"]

        basis_ctx = self._resolve_basis_and_density_fitting(
            method_id=method_id,
            basis=basis,
            basis_representation=basis_representation,
            auxiliary_basis=auxiliary_basis,
            correlation_auxiliary_basis=correlation_auxiliary_basis,
            density_fitting=density_fitting,
            density_fitting_relative_threshold=density_fitting_relative_threshold,
            density_fitting_memory_budget_bytes=density_fitting_memory_budget_bytes,
            device=device,
            device_id=device_id,
            supplied_method_ir=supplied_method_ir,
            selected_library=selected_library,
        )
        basis = basis_ctx["basis"]
        auxiliary_basis = basis_ctx["auxiliary_basis"]
        correlation_auxiliary_basis = basis_ctx["correlation_auxiliary_basis"]
        basis_representation = basis_ctx["basis_representation"]
        representations = basis_ctx["representations"]
        fixed_method_basis = basis_ctx["fixed_method_basis"]
        resolve_orbital_name = basis_ctx["resolve_orbital_name"]
        resolve_auxiliary_name = basis_ctx["resolve_auxiliary_name"]
        resolve_correlation_auxiliary_name = basis_ctx[
            "resolve_correlation_auxiliary_name"
        ]
        selected_library = basis_ctx["selected_library"]
        density_fitting_mode = basis_ctx["density_fitting_mode"]
        intrinsic_df_rccsdt = basis_ctx["intrinsic_df_rccsdt"]
        unrestricted_correlated = basis_ctx["unrestricted_correlated"]

        self._native_method_name = method.lower()
        self._method_name = (
            automatic_libxc_public_name
            or discovered_method_name
            or self._native_method_name
        )
        self._automatic_libxc_name = (
            None
            if automatic_libxc_resolution is None
            else automatic_libxc_resolution.capability.name
        )
        self._method = method_id
        precision_modes = {
            "fp64": _native.PRECISION_FP64,
            "auto": _native.PRECISION_AUTO,
        }
        try:
            self._precision_mode = precision_modes[str(precision).lower()]
        except KeyError as error:
            raise ValueError("precision must be 'fp64' or 'auto'") from error
        self._validate_correlation_budgets(
            device=device,
            _application_precision_budget=_application_precision_budget,
            _correlation_convergence_budget=_correlation_convergence_budget,
            _correlation_preconvergence=_correlation_preconvergence,
        )
        selected_library = self._resolve_ks_and_dispersion_options(
            ks_options=ks_options,
            requested_ks_options=requested_ks_options,
            supplied_method_ir=supplied_method_ir,
            discovered_native_graph=discovered_native_graph,
            named_model=named_model,
            canonical_method=canonical_method,
            device=device,
            device_id=device_id,
            density_fitting_mode=density_fitting_mode,
            auxiliary_basis=auxiliary_basis,
            resource_budget=resource_budget,
            precision=precision,
            fixed_method_basis=fixed_method_basis,
            basis=basis,
            selected_library=selected_library,
        )
        self._validate_method_controls_and_bind_state(
            device=device,
            device_id=device_id,
            basis_representation=basis_representation,
            representations=representations,
            density_fitting_mode=density_fitting_mode,
            density_fitting_relative_threshold=density_fitting_relative_threshold,
            density_fitting_memory_budget_bytes=density_fitting_memory_budget_bytes,
            cpu_packed_eri_maximum_bytes=cpu_packed_eri_maximum_bytes,
            target_accuracy=target_accuracy,
            resource_budget=resource_budget,
            max_iterations=max_iterations,
            energy_tolerance=energy_tolerance,
            density_tolerance=density_tolerance,
            diis_history=diis_history,
            screening_tolerance=screening_tolerance,
            correlation_memory_budget_bytes=correlation_memory_budget_bytes,
            mp2_denominator_threshold=mp2_denominator_threshold,
            ccsd_max_iterations=ccsd_max_iterations,
            ccsd_diis_history=ccsd_diis_history,
            ccsd_energy_tolerance=ccsd_energy_tolerance,
            ccsd_residual_tolerance=ccsd_residual_tolerance,
            ccsd_denominator_threshold=ccsd_denominator_threshold,
            ccsd_damping=ccsd_damping,
            ccsd_level_shift=ccsd_level_shift,
            ccsd_frozen_core=ccsd_frozen_core,
            frozen_core=frozen_core,
        )
        basis, auxiliary_basis = self._bind_library_and_transport(
            selected_library=selected_library,
            device=device,
            basis=basis,
            auxiliary_basis=auxiliary_basis,
            correlation_auxiliary_basis=correlation_auxiliary_basis,
            basis_representation=basis_representation,
            resolve_orbital_name=resolve_orbital_name,
            resolve_auxiliary_name=resolve_auxiliary_name,
            resolve_correlation_auxiliary_name=resolve_correlation_auxiliary_name,
            ccsd_energy_tolerance=ccsd_energy_tolerance,
            ccsd_residual_tolerance=ccsd_residual_tolerance,
            _correlation_convergence_budget=_correlation_convergence_budget,
            _correlation_preconvergence=_correlation_preconvergence,
        )
        self._finalize_execution_configuration(
            method=method,
            auxiliary_basis=auxiliary_basis,
            density_fitting_mode=density_fitting_mode,
            device=device,
            target_accuracy=target_accuracy,
            energy_tolerance=energy_tolerance,
            density_tolerance=density_tolerance,
            intrinsic_df_rccsdt=intrinsic_df_rccsdt,
            unrestricted_correlated=unrestricted_correlated,
            precision_modes=precision_modes,
            _execution_selector=_execution_selector,
        )

    def _validate_common_init_options(
        self,
        *,
        method: typing.Any,
        device: str,
        density_fitting: str | bool,
        auxiliary_basis: typing.Any,
        correlation_auxiliary_basis: typing.Any = None,
        ks_options: typing.Any,
        target_accuracy: TargetAccuracy | None,
        resource_budget: typing.Any,
        provider_initialization: typing.Any,
        initial_guess: InitialGuessSpec | typing.Literal["auto"] | None,
        stability_check: bool | str | StabilityCheckOptions | None = None,
        dispersion_memory_budget_bytes: int,
        cpu_packed_eri_maximum_bytes: int,
    ) -> None:
        """Validate device, budget, initial-guess, and provider-intent arguments before library loading."""
        if target_accuracy is not None and not isinstance(
            target_accuracy, TargetAccuracy
        ):
            raise TypeError("target_accuracy must be a TargetAccuracy contract")
        self._target_accuracy = target_accuracy
        if resource_budget is not None:
            from generative_compiler.common.resources import ResourceBudget

            if not isinstance(resource_budget, ResourceBudget):
                raise TypeError("resource_budget must be a ResourceBudget")
        self._resource_budget = resource_budget
        self._provider_initialization_intent = None
        if provider_initialization is not None:
            from .provider_initialization import ProviderInitializationIntent

            if not isinstance(provider_initialization, ProviderInitializationIntent):
                raise TypeError("provider_initialization must be an immutable intent")
            conventional = density_fitting is False or (
                isinstance(density_fitting, str) and density_fitting.lower() == "none"
            )
            if (
                not isinstance(method, str)
                or method.lower() not in {"mp2", "ccsd", "rccsd"}
                or str(device).lower() != "cuda"
                or not conventional
                or auxiliary_basis is not None
                or correlation_auxiliary_basis is not None
                or ks_options is not None
                or resource_budget is not None
            ):
                raise NotImplementedError(
                    "provider intent requires scalar conventional CUDA MP2/RCCSD without a ledger"
                )
            self._provider_initialization_intent = ProviderInitializationIntent(
                provider_initialization.allowance_bytes
            )
        self._automatic_initial_guess = (
            isinstance(initial_guess, str) and initial_guess == "auto"
        )
        self._native_automatic_initial_guess_kind: int | None = None
        if (
            not self._automatic_initial_guess
            and initial_guess is not None
            and not isinstance(initial_guess, InitialGuessSpec)
        ):
            raise TypeError("initial_guess must be 'auto', an InitialGuessSpec or None")
        self._initial_guess = None if self._automatic_initial_guess else initial_guess
        from .orbital_stability import normalize_stability_check

        self._stability_check = normalize_stability_check(stability_check)
        if (
            type(dispersion_memory_budget_bytes) is not int
            or not 0 < dispersion_memory_budget_bytes < 2**64
        ):
            raise ValueError(
                "dispersion_memory_budget_bytes must be a positive uint64 integer"
            )
        self._dispersion_memory_budget_bytes = dispersion_memory_budget_bytes
        if (
            type(cpu_packed_eri_maximum_bytes) is not int
            or not 0 <= cpu_packed_eri_maximum_bytes < 2**64
        ):
            raise ValueError(
                "cpu_packed_eri_maximum_bytes must be a nonnegative uint64 integer"
            )
        self._cpu_packed_eri_maximum_bytes = cpu_packed_eri_maximum_bytes
        self._dispersion_method_ir = None
        if device not in {"cpu", "cuda"}:
            raise ValueError("device must be 'cpu' or 'cuda'")

    def _resolve_method_input(
        self,
        *,
        method: typing.Any,
        device: str,
        device_id: int,
        density_fitting: str | bool,
        auxiliary_basis: typing.Any,
        precision: str,
        initial_guess: typing.Any,
        resource_budget: typing.Any,
        cpu_packed_eri_maximum_bytes: int,
        ks_options: typing.Any,
        selected_library: typing.Any,
    ) -> dict[str, typing.Any]:
        """Resolve string selectors, automatic Libxc, compiled user XC, and MethodIR inputs to a native method ID."""
        automatic_libxc_resolution = None
        automatic_libxc_public_name = None
        automatic_libxc_transport = None
        discovered_native_graph = None
        named_model = None
        canonical_method = None
        native_method_id = None

        from generativeqc_compiler.method import (
            D3Spec,
            D4Spec,
            DispersionCorrectionPrimitive,
            GeometricCounterpoisePrimitive,
            MethodIR,
            resolve_method,
        )

        from ._xc_user_ks import CompiledExpressionMethod, user_xc

        self._compiled_user_xc = (
            method if type(method) is CompiledExpressionMethod else None
        )
        if self._compiled_user_xc is not None:
            method = self._compiled_user_xc.method_ir
            if device == "cuda" and self._compiled_user_xc._cuda_path is None:
                raise NotImplementedError(
                    "CUDA user XC requires an explicitly compiled CUDA artifact"
                )
            direct = auxiliary_basis is None and (
                density_fitting is False or str(density_fitting).lower() == "none"
            )
            explicit_df = (
                device in ("cpu", "cuda")
                and str(density_fitting).lower() == device
                and auxiliary_basis is not None
            )
            if (
                str(precision).lower() != "fp64"
                or not (direct or explicit_df)
                or initial_guess not in (None, "auto")
                or resource_budget is not None
                or cpu_packed_eri_maximum_bytes
            ):
                raise NotImplementedError(
                    "compiled user XC requires Direct FP64 or explicit CPU/CUDA FP64 DF-J "
                    "without preliminary SCF or explicit resource budgets"
                )
            self._automatic_initial_guess = False
            self._initial_guess = None
        elif user_xc(method):
            raise ValueError(
                "user XC requires explicit xc.compile_expression_method compilation"
            )

        discovered_method_name = None
        if isinstance(method, str):
            from .ks import (
                _automatic_libxc_prefix,
                parse_automatic_libxc_selector,
            )

            canonical_method = method.lower()
            if _automatic_libxc_prefix(method) is not None and selected_library is None:
                selected_library = _native.load_library(
                    device=device, device_id=int(device_id)
                )
            automatic = parse_automatic_libxc_selector(
                method, native_library=selected_library
            )
            if automatic is not None:
                # Native selectors do not consume the bulk-XC resolver or its
                # compiler evidence; load that path only for an automatic KS request.
                from generativeqc_compiler.method import resolve_bulk_ks

                name, spin = automatic
                automatic_libxc_public_name = canonical_method
                automatic_libxc_resolution = resolve_bulk_ks(
                    name, spin=spin, backend=device
                )
                automatic_libxc_transport = _automatic_libxc_transport(
                    automatic_libxc_resolution.required_ingredients, spin
                )
                method = automatic_libxc_resolution.method
            else:
                composite = _COMPOSITE_METHOD_ALIASES.get(canonical_method)
                if composite is None:
                    # Built-in Libxc aliases already selected a library. Bind
                    # their options against its graph instead of the offline
                    # preflight, which only protects the pre-load boundary.
                    if ks_options is not None and selected_library is None:
                        from .ks import KsOptions

                        if (
                            isinstance(ks_options, KsOptions)
                            and ks_options._method_ir is None
                            and (
                                ks_options.composition is not None
                                or ks_options.functional is not None
                            )
                        ):
                            from .ks import (
                                _validate_named_ks_functional,
                                resolve_ks_method,
                            )

                            try:
                                named, expected = resolve_ks_method(canonical_method)
                            except ValueError:
                                pass
                            else:
                                # Validate caller-owned bindings before native discovery
                                # loads a library; unsupported overrides must fail closed.
                                if ks_options.composition is not None:
                                    if ks_options.composition.spin != named.spin:
                                        raise NotImplementedError(
                                            "KS composition/spin disagrees with native family selector"
                                        )
                                elif ks_options.functional is not None:
                                    _validate_named_ks_functional(
                                        ks_options.functional, expected
                                    )
                    if selected_library is None:
                        selected_library = _native.load_library(
                            device=device, device_id=int(device_id)
                        )
                    from ._method_native import resolve_canonical_id

                    native_method_id = resolve_canonical_id(
                        selected_library, canonical_method
                    )
                carrier_id = native_method_id
                if carrier_id is None:
                    carrier_id = _METHODS.get(canonical_method)
                native_graph = None
                if (
                    carrier_id is None
                    or carrier_id in _method_manifest.NATIVE_DFT_METHOD_IDS
                ):
                    # Bind named identity to this calculator's selected backend.
                    from ._named_ks import resolve_named_model

                    if selected_library is None:
                        selected_library = _native.load_library(
                            device=device, device_id=int(device_id)
                        )
                    named_model = resolve_named_model(
                        selected_library,
                        canonical_method,
                        _native.BACKEND_CUDA
                        if device == "cuda"
                        else _native.BACKEND_CPU_REFERENCE,
                    )
                    if named_model is not None:
                        native_graph = named_model.graph
                if composite is not None:
                    identifier, spin = composite
                    method = (
                        native_graph
                        if native_graph is not None
                        else resolve_method(identifier, spin=spin)
                    )
                elif carrier_id is not None:
                    # A stable ABI carrier still preserves user-supplied KS
                    # options; only its default graph comes from discovery.
                    discovered_native_graph = native_graph
                else:
                    from ._named_ks import CorrectionRole
                    from .ks import (
                        KsOptions,
                        _dispersion_electronic_projection,
                        _named_dft_carrier_for_ir,
                        resolve_ks_method,
                    )

                    discovered_native_graph = native_graph
                    if discovered_native_graph is not None:
                        discovered_ir = discovered_native_graph
                    else:
                        try:
                            discovered_ir, _ = resolve_ks_method(canonical_method)
                        except ValueError as error:
                            raise ValueError(f"unknown method {method!r}") from error
                    carrier = named_model.facade_carrier if named_model else None
                    if carrier is None:
                        carrier = _named_dft_carrier_for_ir(discovered_ir)
                    from generativeqc_compiler.method.pt2 import (
                        PT2CorrelationPrimitive,
                    )

                    role = named_model.correction_role if named_model else None
                    has_pt2 = any(
                        isinstance(node, PT2CorrelationPrimitive)
                        for node in discovered_ir.primitives
                    )
                    if role is CorrectionRole.DETACHED or has_pt2:
                        electronic_graph = _dispersion_electronic_projection(
                            discovered_ir
                        )
                        if electronic_graph is None:
                            raise RuntimeError(
                                "native KS catalog lacks its detached correction"
                            )
                    elif (
                        role is None
                        and carrier != "pbe-d4-rks"
                        and not any(
                            isinstance(node, GeometricCounterpoisePrimitive)
                            for node in discovered_ir.primitives
                        )
                    ):
                        electronic_graph = _dispersion_electronic_projection(
                            discovered_ir
                        )
                    else:
                        electronic_graph = None
                    execution_ir = discovered_ir
                    if electronic_graph is not None:
                        execution_ir = electronic_graph
                        self._dispersion_method_ir = discovered_ir
                    if ks_options is None:
                        ks_options = KsOptions(composition=execution_ir)
                    elif not isinstance(ks_options, KsOptions):
                        raise TypeError("ks_options must be KsOptions")
                    elif (
                        ks_options.functional is not None
                        or ks_options.composition is not None
                    ):
                        raise ValueError(
                            "a discovered DFT method owns its KS composition; "
                            "ks_options may only set execution controls"
                        )
                    else:
                        ks_options = replace(ks_options, composition=execution_ir)
                    discovered_method_name = canonical_method
                    method = carrier

        supplied_method_ir = method if isinstance(method, MethodIR) else None
        if supplied_method_ir is not None:
            corrections = tuple(
                node
                for node in supplied_method_ir.primitives
                if isinstance(node, DispersionCorrectionPrimitive)
            )
            gcp_nodes = tuple(
                node
                for node in supplied_method_ir.primitives
                if isinstance(node, GeometricCounterpoisePrimitive)
            )
            if corrections:
                if len(corrections) != 1:
                    raise NotImplementedError(
                        "Calculator MethodIR execution requires exactly one supported dispersion correction"
                    )
                correction = corrections[0].specification
                if isinstance(correction, D3Spec):
                    if gcp_nodes:
                        raise NotImplementedError(
                            "Calculator D3 execution does not accept a gCP primitive"
                        )
                elif isinstance(correction, D4Spec):
                    # MethodIR seals this identifier to the canonical primitives
                    # and basis; another manifest lookup cannot strengthen the gate.
                    if gcp_nodes and (
                        len(gcp_nodes) != 1
                        or supplied_method_ir.identifier != "R2SCAN-3c"
                    ):
                        raise NotImplementedError(
                            "Calculator D4+gCP execution requires the canonical composite MethodIR"
                        )
                else:
                    raise NotImplementedError(
                        "Calculator MethodIR execution does not support this correction family"
                    )
            elif gcp_nodes:
                raise NotImplementedError(
                    "Calculator MethodIR execution does not accept gCP without its qualified composite owner"
                )

            electronic_primitives = tuple(
                node
                for node in supplied_method_ir.primitives
                if not isinstance(
                    node,
                    (
                        DispersionCorrectionPrimitive,
                        GeometricCounterpoisePrimitive,
                    ),
                )
            )
            electronic_ir = (
                supplied_method_ir
                if not corrections and not gcp_nodes
                else replace(
                    supplied_method_ir,
                    identifier=f"{supplied_method_ir.identifier}/electronic",
                    primitives=electronic_primitives,
                    basis=None,
                )
            )
            if automatic_libxc_resolution is not None:
                if electronic_ir.identity != automatic_libxc_resolution.method.identity:
                    raise RuntimeError(
                        "automatic Libxc MethodIR changed during Calculator resolution"
                    )
                if automatic_libxc_transport is None:
                    raise RuntimeError(
                        "automatic Libxc native transport was not resolved"
                    )
                method = automatic_libxc_transport
            else:
                from .ks import native_dft_carrier_for_ir

                method = native_dft_carrier_for_ir(electronic_ir)

            from .ks import SCF_DOMAIN, KsOptions, scf_domain_for_method

            if ks_options is None:
                ks_options = KsOptions(
                    composition=electronic_ir,
                    scf_domain=(
                        scf_domain_for_method(electronic_ir)
                        if automatic_libxc_resolution is not None
                        else SCF_DOMAIN
                    ),
                )
            elif not isinstance(ks_options, KsOptions):
                raise TypeError("ks_options must be KsOptions")
            elif (
                ks_options.functional is not None or ks_options.composition is not None
            ):
                raise ValueError(
                    "a MethodIR calculator owns its KS composition; ks_options may only set execution controls"
                )
            else:
                ks_options = replace(
                    ks_options,
                    composition=electronic_ir,
                    scf_domain=(
                        scf_domain_for_method(electronic_ir)
                        if automatic_libxc_resolution is not None
                        else ks_options.scf_domain
                    ),
                )
            if corrections:
                self._dispersion_method_ir = supplied_method_ir

        resolved_name = method.lower() if isinstance(method, str) else None
        method_id = (
            native_method_id
            if resolved_name is not None and resolved_name == canonical_method
            else None
        )
        if method_id is None and resolved_name is not None:
            method_id = _METHODS.get(resolved_name)
        if method_id is None:
            raise ValueError(f"unknown method {method!r}")
        return {
            "method": method,
            "ks_options": ks_options,
            "selected_library": selected_library,
            "canonical_method": canonical_method,
            "discovered_native_graph": discovered_native_graph,
            "named_model": named_model,
            "supplied_method_ir": supplied_method_ir,
            "automatic_libxc_resolution": automatic_libxc_resolution,
            "automatic_libxc_public_name": automatic_libxc_public_name,
            "discovered_method_name": discovered_method_name,
            "method_id": method_id,
        }

    def _resolve_basis_and_density_fitting(
        self,
        *,
        method_id: int,
        basis: typing.Any,
        basis_representation: str | None,
        auxiliary_basis: typing.Any,
        correlation_auxiliary_basis: typing.Any = None,
        density_fitting: str | bool,
        density_fitting_relative_threshold: float,
        density_fitting_memory_budget_bytes: int,
        device: str,
        device_id: int,
        supplied_method_ir: typing.Any,
        selected_library: typing.Any,
    ) -> dict[str, typing.Any]:
        """Validate and snapshot orbital/auxiliary basis settings and density-fitting mode."""
        from generativeqc_compiler.method import validate_basis_snapshot

        representations = {
            "cartesian": _native.BASIS_CARTESIAN,
            "spherical": _native.BASIS_SPHERICAL,
        }
        intrinsic_xtb_basis = method_id in (
            _native.METHOD_GFN1_XTB,
            _native.METHOD_GFN2_XTB,
        )
        resolve_orbital_name = resolve_auxiliary_name = (
            resolve_correlation_auxiliary_name
        ) = False
        fixed_method_basis = False
        if intrinsic_xtb_basis:
            xtb_label = (
                "GFN1-xTB" if method_id == _native.METHOD_GFN1_XTB else "GFN2-xTB"
            )
            if basis is not None:
                raise ValueError(
                    f"{xtb_label} uses its intrinsic minimal basis; omit the basis argument"
                )
            if basis_representation not in (None, "cartesian"):
                raise ValueError(
                    f"{xtb_label} does not accept a Gaussian basis representation"
                )
            if auxiliary_basis is not None or correlation_auxiliary_basis is not None:
                raise ValueError(
                    f"{xtb_label} does not accept an auxiliary Gaussian basis"
                )
            basis_representation = "cartesian"
        else:
            if basis is None:
                if (
                    supplied_method_ir is not None
                    and supplied_method_ir.basis is not None
                ):
                    if selected_library is None:
                        selected_library = _native.load_library(
                            device=device, device_id=int(device_id)
                        )
                    if supplied_method_ir.identifier == "R2SCAN-3c":
                        from .r2scan3c import load_r2scan3c_basis

                        basis = load_r2scan3c_basis(library=selected_library)
                    else:
                        from .r2scan3c import load_bound_basis

                        suffix = (
                            "uks" if supplied_method_ir.spin == "polarized" else "rks"
                        )
                        basis = load_bound_basis(
                            f"{supplied_method_ir.identifier.lower()}-{suffix}",
                            library=selected_library,
                        )
                else:
                    basis = "sto-3g"
            fixed_method_basis = (
                supplied_method_ir is not None and supplied_method_ir.basis is not None
            )
            resolve_orbital_name = (
                isinstance(basis, str)
                and not basis.endswith(".json")
                and not fixed_method_basis
            )
            if not resolve_orbital_name:
                basis = _snapshot_basis(basis, basis_representation)
            if fixed_method_basis:
                validate_basis_snapshot(supplied_method_ir.basis, basis)
            if basis_representation is None:
                basis_representation = (
                    basis.representation if isinstance(basis, BasisSet) else "cartesian"
                )
            if basis_representation not in representations:
                raise ValueError(
                    "basis_representation must be 'cartesian' or 'spherical'"
                )
            resolve_auxiliary_name = isinstance(
                auxiliary_basis, str
            ) and not auxiliary_basis.endswith(".json")
            if auxiliary_basis is not None and not resolve_auxiliary_name:
                auxiliary_basis = _snapshot_basis(
                    auxiliary_basis,
                    None
                    if isinstance(auxiliary_basis, (BasisSet, os.PathLike))
                    or (
                        isinstance(auxiliary_basis, str)
                        and auxiliary_basis.endswith(".json")
                    )
                    else basis_representation,
                )
            resolve_correlation_auxiliary_name = isinstance(
                correlation_auxiliary_basis, str
            ) and not correlation_auxiliary_basis.endswith(".json")
            if (
                correlation_auxiliary_basis is not None
                and not resolve_correlation_auxiliary_name
            ):
                correlation_auxiliary_basis = _snapshot_basis(
                    correlation_auxiliary_basis,
                    None
                    if isinstance(correlation_auxiliary_basis, (BasisSet, os.PathLike))
                    or (
                        isinstance(correlation_auxiliary_basis, str)
                        and correlation_auxiliary_basis.endswith(".json")
                    )
                    else basis_representation,
                )
        intrinsic_df_rccsdt = method_id == _native.METHOD_DF_RCCSD_T
        if intrinsic_df_rccsdt:
            if auxiliary_basis is None:
                raise ValueError("df-rccsd(t) requires an explicit auxiliary_basis")
            if (
                density_fitting is True
                or density_fitting is False
                or str(density_fitting).lower() == "none"
            ):
                density_fitting = "cuda" if device == "cuda" else "cpu"
        if isinstance(density_fitting, bool):
            density_fitting = "cpu" if density_fitting else "none"
        density_fitting_modes = {
            "none": _native.DENSITY_FITTING_NONE,
            "cpu": _native.DENSITY_FITTING_CPU_REFERENCE,
            "cuda": _native.DENSITY_FITTING_CUDA,
            "auto": _native.DENSITY_FITTING_AUTO,
            "correlation_cuda": _native.DENSITY_FITTING_CORRELATION_CUDA,
            "full_cuda": _native.DENSITY_FITTING_FULL_CUDA,
        }
        try:
            density_fitting_mode = density_fitting_modes[str(density_fitting).lower()]
        except KeyError as error:
            raise ValueError(
                "density_fitting must be 'none', 'cpu', 'cuda', 'auto', 'correlation_cuda', or 'full_cuda'"
            ) from error
        unrestricted_correlated = method_id in (
            _native.METHOD_UMP2,
            _native.METHOD_UCCSD,
            _native.METHOD_UCCSD_T,
        )
        if density_fitting_mode == _native.DENSITY_FITTING_FULL_CUDA:
            if (
                method_id not in (_native.METHOD_MP2, _native.METHOD_DF_RCCSD_T)
                and not unrestricted_correlated
            ):
                raise ValueError("full_cuda requires a qualified correlated method")
            if auxiliary_basis is None:
                raise ValueError(
                    "full DF requires an explicit shared JK/correlation auxiliary basis"
                )
        if density_fitting_mode == _native.DENSITY_FITTING_CORRELATION_CUDA:
            if method_id != _native.METHOD_MP2 and not unrestricted_correlated:
                raise ValueError(
                    "correlation_cuda density fitting is an MP2 reference contract"
                )
            if auxiliary_basis is None:
                raise ValueError(
                    "correlation-only DF-MP2 requires an explicit auxiliary basis"
                )
        if intrinsic_df_rccsdt:
            required_modes = (
                (_native.DENSITY_FITTING_CUDA, _native.DENSITY_FITTING_FULL_CUDA)
                if device == "cuda"
                else (
                    _native.DENSITY_FITTING_CPU_REFERENCE,
                    _native.DENSITY_FITTING_FULL_CUDA,
                )
            )
            if density_fitting_mode not in (
                *required_modes,
                _native.DENSITY_FITTING_AUTO,
            ):
                raise NotImplementedError(
                    "DF-RCCSD(T) density fitting must match its device"
                )
        if (
            auxiliary_basis is not None
            and density_fitting_mode == _native.DENSITY_FITTING_NONE
        ):
            raise ValueError("auxiliary_basis requires density_fitting to be enabled")
        if correlation_auxiliary_basis is not None:
            if density_fitting_mode == _native.DENSITY_FITTING_NONE:
                raise ValueError(
                    "correlation_auxiliary_basis requires density_fitting to be enabled"
                )
            if auxiliary_basis is None:
                raise ValueError(
                    "correlation_auxiliary_basis requires an explicit auxiliary_basis (JKFIT)"
                )
            if unrestricted_correlated:
                raise NotImplementedError(
                    "separate correlation_auxiliary_basis is not yet implemented for unrestricted methods"
                )
            if method_id == _native.METHOD_DF_RCCSD_T:
                if density_fitting_mode != _native.DENSITY_FITTING_FULL_CUDA:
                    raise ValueError(
                        "separate correlation_auxiliary_basis for df-ccsd(t) requires density_fitting='full_cuda'"
                    )
            elif method_id == _native.METHOD_MP2:
                if density_fitting_mode == _native.DENSITY_FITTING_CORRELATION_CUDA:
                    raise ValueError(
                        "separate correlation_auxiliary_basis requires a density-fitted HF reference"
                    )
            else:
                raise ValueError(
                    "correlation_auxiliary_basis requires a density-fitted correlated method (mp2 or df-ccsd(t))"
                )
        if not (0.0 < float(density_fitting_relative_threshold) < 1.0):
            raise ValueError(
                "density_fitting_relative_threshold must lie between zero and one"
            )
        if int(density_fitting_memory_budget_bytes) < 0:
            raise ValueError("density_fitting_memory_budget_bytes must be non-negative")
        return {
            "basis": basis,
            "auxiliary_basis": auxiliary_basis,
            "correlation_auxiliary_basis": correlation_auxiliary_basis,
            "basis_representation": basis_representation,
            "representations": representations,
            "fixed_method_basis": fixed_method_basis,
            "resolve_orbital_name": resolve_orbital_name,
            "resolve_auxiliary_name": resolve_auxiliary_name,
            "resolve_correlation_auxiliary_name": resolve_correlation_auxiliary_name,
            "selected_library": selected_library,
            "density_fitting_mode": density_fitting_mode,
            "intrinsic_df_rccsdt": intrinsic_df_rccsdt,
            "unrestricted_correlated": unrestricted_correlated,
        }

    def _validate_correlation_budgets(
        self,
        *,
        device: str,
        _application_precision_budget: typing.Any,
        _correlation_convergence_budget: typing.Any,
        _correlation_preconvergence: str | None,
    ) -> None:
        """Validate internal correlation convergence, preconvergence, and precision budgets."""
        # CBS convergence allowances share the size-tagged transport, but have
        # a separate capability. An independent execution extension can request
        # bounded auxiliary warmup without relaxing any final stopping limit.
        self._correlation_convergence_budget = _correlation_convergence_budget
        if _correlation_convergence_budget is not None:
            from .force_aware_numerics import TargetErrorBudget

            if not isinstance(_correlation_convergence_budget, TargetErrorBudget):
                raise TypeError("correlation convergence requires a TargetErrorBudget")
            if _application_precision_budget is not None:
                raise ValueError("correlation and arithmetic budgets are exclusive")
            if self._method not in {
                _native.METHOD_MP2,
                _native.METHOD_RCCSD,
                _native.METHOD_RCCSD_T,
                _native.METHOD_DF_RCCSD_T,
            }:
                raise ValueError("correlation convergence requires closed-shell MP2/CC")
        if _correlation_preconvergence not in (None, "auto", "fp64", "mixed"):
            raise ValueError("correlation preconvergence must be auto/fp64/mixed")
        if _correlation_preconvergence is not None and (
            self._method != _native.METHOD_DF_RCCSD_T or device != "cuda"
        ):
            raise NotImplementedError(
                "correlation preconvergence requires CUDA DF-CCSD(T)"
            )
        self._correlation_preconvergence = None
        self._correlation_preconvergence_fallback = None
        self._application_precision_budget = _application_precision_budget

    def _resolve_ks_and_dispersion_options(
        self,
        *,
        ks_options: typing.Any,
        requested_ks_options: typing.Any,
        supplied_method_ir: typing.Any,
        discovered_native_graph: typing.Any,
        named_model: typing.Any,
        canonical_method: str | None,
        device: str,
        device_id: int,
        density_fitting_mode: int,
        auxiliary_basis: typing.Any,
        resource_budget: typing.Any,
        precision: str,
        fixed_method_basis: bool,
        basis: typing.Any,
        selected_library: typing.Any,
    ) -> typing.Any:
        """Resolve KS execution options, COSX-v1 admission, and dispersion resource-budget support."""
        from generativeqc_compiler.method import (
            D3Spec,
            D4Spec,
            DispersionCorrectionPrimitive,
            GeometricCounterpoisePrimitive,
        )

        self._ks_options = None
        if self._method in _method_manifest.NATIVE_DFT_METHOD_IDS:
            from .ks import KsOptions, resolve_ks_options

            if supplied_method_ir is None and isinstance(ks_options, KsOptions):
                full_graph = ks_options.composition or ks_options._method_ir
                if full_graph is not None:
                    corrections = tuple(
                        node
                        for node in full_graph.primitives
                        if isinstance(node, DispersionCorrectionPrimitive)
                    )
                    # Leave non-D3 recipes to the existing native resolver;
                    # explicit/resolved PBE-D4 options already have an owner.
                    if any(
                        isinstance(node.specification, D3Spec) for node in corrections
                    ):
                        if len(corrections) != 1 or not isinstance(
                            corrections[0].specification, D3Spec
                        ):
                            raise NotImplementedError(
                                "Calculator supports exactly one D3 correction primitive"
                            )
                        electronic_graph = replace(
                            full_graph,
                            identifier=f"{full_graph.identifier}/electronic",
                            primitives=tuple(
                                node
                                for node in full_graph.primitives
                                if not isinstance(node, DispersionCorrectionPrimitive)
                            ),
                        )
                        ks_options = replace(
                            ks_options,
                            functional=None,
                            composition=electronic_graph,
                        )
                        self._dispersion_method_ir = full_graph
            ks_resolution_name = (
                self._native_method_name
                if self._automatic_libxc_name is not None
                else self._method_name
            )
            named_policy = None
            if discovered_native_graph is not None and (
                requested_ks_options is None
                or (
                    isinstance(requested_ks_options, KsOptions)
                    and requested_ks_options.composition is None
                    and requested_ks_options.functional is None
                    and requested_ks_options._method_ir is None
                )
            ):
                from ._named_ks import (
                    select_cuda_execution_policy,
                    select_execution_policy,
                )

                select_policy = (
                    select_execution_policy
                    if device == "cpu"
                    else select_cuda_execution_policy
                )
                named_policy = select_policy(
                    selected_library,
                    canonical_method,
                    discovered_native_graph.identity,
                    requested_ks_options,
                )
            self._ks_options = resolve_ks_options(
                ks_resolution_name,
                ks_options,
                _named_graph=discovered_native_graph,
                _named_policy=named_policy,
            )
            from .ks import _automatic_semilocal_name

            # Explicit MethodIR/composition inputs use the same capability
            # boundary as selectors; their transport family grants no forces.
            self._automatic_libxc_name = _automatic_semilocal_name(
                self._ks_options.method_ir
            )
        elif ks_options is not None:
            raise ValueError("ks_options requires a supported RKS/UKS method")
        cosx_v1 = (
            self._ks_options is not None
            and self._ks_options.exchange_provider == "cosx-v1"
        )
        if cosx_v1 and (
            device != "cuda"
            or self._precision_mode != _native.PRECISION_FP64
            or density_fitting_mode != _native.DENSITY_FITTING_CUDA
            or auxiliary_basis is None
            or self._dispersion_method_ir is not None
            or resource_budget is not None
        ):
            raise NotImplementedError(
                "COSX-v1 requires uncorrected FP64 CUDA KS with explicit CUDA RI-J "
                "and no shared resource budget"
            )
        if cosx_v1:
            if self._initial_guess is not None:
                raise NotImplementedError(
                    "COSX-v1 supports only the native Hcore cold guess"
                )
            self._automatic_initial_guess = False
        if self._dispersion_method_ir is not None and resource_budget is not None:
            from ._named_ks import (
                CorrectionRole,
                cpu_r2scan3c_host_program,
                cuda_gqc_rxn3c_resource_graph,
                cuda_r2scan3c_resource_graph,
            )

            def composite_resource_graph() -> bool:
                """Authenticate the backend-specific native composite owner."""
                nonlocal selected_library
                graph = self._dispersion_method_ir
                if graph.identifier == "GQC-RXN-3C":
                    return device == "cuda" and cuda_gqc_rxn3c_resource_graph(
                        graph, device
                    )
                if graph.identifier != "R2SCAN-3c":
                    return False
                if device == "cuda":
                    return cuda_r2scan3c_resource_graph(graph, device)
                if selected_library is None:
                    selected_library = _native.load_library(
                        device=device, device_id=int(device_id)
                    )
                if (
                    device != "cpu"
                    or density_fitting_mode
                    not in (
                        _native.DENSITY_FITTING_NONE,
                        _native.DENSITY_FITTING_CPU_REFERENCE,
                        _native.DENSITY_FITTING_AUTO,
                    )
                    or self._automatic_initial_guess
                    or self._initial_guess is not None
                    or str(precision).lower() != "fp64"
                    or not fixed_method_basis
                    or graph.basis.ecp_core_electrons
                    or any(
                        element.ecp_core_electrons
                        for element in getattr(basis, "elements", ())
                    )
                ):
                    return False
                # Both a selector and an explicit MethodIR must match the
                # native catalog by value, not by Python object identity.
                return cpu_r2scan3c_host_program(selected_library, graph) is not None

            if (
                named_model is not None
                and named_model.correction_role is not None
                and self._dispersion_method_ir is named_model.graph
            ):
                # This is only the existing correction-shape gate, not a
                # promise that a particular resource plan can be prepared.
                correction_budget_supported = (
                    named_model.correction_role is CorrectionRole.DETACHED
                    or (
                        named_model.correction_role is CorrectionRole.BOUND
                        and composite_resource_graph()
                    )
                )
            else:
                correction_nodes = tuple(
                    node
                    for node in self._dispersion_method_ir.primitives
                    if isinstance(node, DispersionCorrectionPrimitive)
                )
                correction_budget_supported = (
                    len(correction_nodes) == 1
                    and isinstance(correction_nodes[0].specification, (D3Spec, D4Spec))
                    and (
                        not any(
                            isinstance(node, GeometricCounterpoisePrimitive)
                            for node in self._dispersion_method_ir.primitives
                        )
                        or composite_resource_graph()
                    )
                )
            if not correction_budget_supported:
                raise NotImplementedError(
                    "global resource_budget supports individual D3/D4, native CUDA "
                    "r2SCAN-3c, or explicit Hcore Direct/DF CPU r2SCAN-3c"
                )
        return selected_library

    def _validate_method_controls_and_bind_state(
        self,
        *,
        device: str,
        device_id: int,
        basis_representation: str,
        representations: dict[str, int],
        density_fitting_mode: int,
        density_fitting_relative_threshold: float,
        density_fitting_memory_budget_bytes: int,
        cpu_packed_eri_maximum_bytes: int,
        target_accuracy: TargetAccuracy | None,
        resource_budget: typing.Any,
        max_iterations: int,
        energy_tolerance: float | None,
        density_tolerance: float | None,
        diis_history: int,
        screening_tolerance: float | None,
        correlation_memory_budget_bytes: int,
        mp2_denominator_threshold: float,
        ccsd_max_iterations: int,
        ccsd_diis_history: int,
        ccsd_energy_tolerance: float,
        ccsd_residual_tolerance: float,
        ccsd_denominator_threshold: float,
        ccsd_damping: float,
        ccsd_level_shift: float,
        ccsd_frozen_core: int,
        frozen_core: int | bool | str | None = None,
    ) -> None:
        """Validate method-specific iteration, tolerance, and correlation controls and bind instance fields."""
        if self._method in (_native.METHOD_GFN1_XTB, _native.METHOD_GFN2_XTB):
            xtb_label = (
                "GFN1-xTB" if self._method == _native.METHOD_GFN1_XTB else "GFN2-xTB"
            )
            # Backend-specific admission is owned by native calculation preparation.
            # Native SDK builds may include GFN2 CUDA while CUDA wheels currently do not.
            if density_fitting_mode != _native.DENSITY_FITTING_NONE:
                raise ValueError(f"{xtb_label} does not use Gaussian density fitting")
            if target_accuracy is not None:
                raise NotImplementedError(
                    f"target_accuracy is not implemented for {xtb_label} yet"
                )
            if resource_budget is not None and self._method == _native.METHOD_GFN1_XTB:
                raise NotImplementedError(
                    f"resource_budget planning is not implemented for {xtb_label} yet"
                )
            for name, value in (
                ("max_iterations", max_iterations),
                ("diis_history", diis_history),
            ):
                if type(value) is not int or not 1 <= value <= 2**31 - 1:
                    raise ValueError(f"{name} must be a positive int32 for {xtb_label}")
            if diis_history > 64:
                raise ValueError(f"{xtb_label} mixer history must not exceed 64")
        if self._method in _CORRELATED_METHODS:
            if target_accuracy is not None:
                raise NotImplementedError(
                    "target_accuracy is not implemented for canonical correlated methods"
                )
            if resource_budget is not None:
                raise NotImplementedError(
                    "resource_budget planning is not implemented for canonical correlated methods"
                )
            for name, value in (
                ("max_iterations", max_iterations),
                ("diis_history", diis_history),
            ):
                if type(value) is not int or not 1 <= value <= 2**32 - 1:
                    raise ValueError(
                        f"{name} must be a positive uint32 for canonical correlated methods"
                    )
        if (
            type(correlation_memory_budget_bytes) is not int
            or not 0 <= correlation_memory_budget_bytes < 2**63
        ):
            raise ValueError(
                "correlation_memory_budget_bytes must be a nonnegative signed-64-bit integer"
            )
        if not np.isfinite(mp2_denominator_threshold) or mp2_denominator_threshold <= 0:
            raise ValueError("mp2_denominator_threshold must be finite and positive")
        if self._method in _COUPLED_CLUSTER_METHODS:
            for name, value in (
                ("ccsd_max_iterations", ccsd_max_iterations),
                ("ccsd_diis_history", ccsd_diis_history),
            ):
                if type(value) is not int or not 0 <= value <= 2**32 - 1:
                    raise ValueError(f"{name} must be a non-negative uint32 for RCCSD")
            if ccsd_max_iterations == 0:
                raise ValueError("ccsd_max_iterations must be positive for RCCSD")
            if ccsd_diis_history == 1 or ccsd_diis_history > 20:
                raise ValueError("ccsd_diis_history must be 0 or 2..20 for RCCSD")
            # Reject malformed values before library loading. The selected native
            # policy supplies the actual ceilings below, before any context exists.
            for name, value in (
                ("ccsd_energy_tolerance", ccsd_energy_tolerance),
                ("ccsd_residual_tolerance", ccsd_residual_tolerance),
            ):
                if not np.isfinite(value) or value <= 0:
                    raise ValueError(f"{name} must be finite and positive")
            if (
                not np.isfinite(ccsd_denominator_threshold)
                or ccsd_denominator_threshold <= 0.0
            ):
                raise ValueError(
                    "ccsd_denominator_threshold must be finite and positive"
                )
            if not np.isfinite(ccsd_damping) or not 0.0 <= ccsd_damping < 1.0:
                raise ValueError("ccsd_damping must be finite and in [0, 1)")
            if not np.isfinite(ccsd_level_shift) or ccsd_level_shift < 0.0:
                raise ValueError("ccsd_level_shift must be finite and non-negative")
        from ._calculator_native import normalize_frozen_core_option

        frozen_count, frozen_auto = normalize_frozen_core_option(
            frozen_core, ccsd_frozen_core
        )
        frozen_requested = frozen_auto or frozen_count > 0
        if frozen_requested and self._method not in _CORRELATED_METHODS:
            raise ValueError(
                "frozen_core is only supported for correlated post-HF methods "
                "(mp2, ump2, rccsd, rccsd(t), df-rccsd(t), uccsd, uccsd(t))"
            )
        self._correlation_memory_budget_bytes = correlation_memory_budget_bytes
        self._mp2_denominator_threshold = float(mp2_denominator_threshold)
        self._ccsd_max_iterations = int(ccsd_max_iterations)
        self._ccsd_diis_history = int(ccsd_diis_history)
        self._ccsd_energy_tolerance = float(ccsd_energy_tolerance)
        self._ccsd_residual_tolerance = float(ccsd_residual_tolerance)
        self._ccsd_denominator_threshold = float(ccsd_denominator_threshold)
        self._ccsd_damping = float(ccsd_damping)
        self._ccsd_level_shift = float(ccsd_level_shift)
        self._ccsd_frozen_core = int(frozen_count)
        self._frozen_core_auto = bool(frozen_auto)
        self._density_fitting_mode = density_fitting_mode
        if cpu_packed_eri_maximum_bytes and (
            device != "cpu"
            or self.method_ir is None
            or self._precision_mode != _native.PRECISION_FP64
            or density_fitting_mode != _native.DENSITY_FITTING_NONE
        ):
            raise ValueError(
                "packed ERI storage requires a named direct FP64 CPU KS method"
            )
        self._density_fitting_relative_threshold = float(
            density_fitting_relative_threshold
        )
        self._density_fitting_memory_budget_bytes = int(
            density_fitting_memory_budget_bytes
        )
        self._basis_representation = representations[basis_representation]
        self._backend = (
            _native.BACKEND_CUDA if device == "cuda" else _native.BACKEND_CPU_REFERENCE
        )
        self._device_name = device
        self._representation_name = basis_representation
        self._device_id = int(device_id)
        self._max_iterations = int(max_iterations)
        # Resolve omitted controls after loading the native capability and the
        # complete method. Explicit values, including tighter ones, are kept.
        self._energy_tolerance = float(
            1e-10 if energy_tolerance is None else energy_tolerance
        )
        self._density_tolerance = float(
            1e-8 if density_tolerance is None else density_tolerance
        )
        self._diis_history = int(diis_history)
        if screening_tolerance is None:
            screening_tolerance = 0.0 if self._method in _CORRELATED_METHODS else 1e-12
        self._screening_tolerance = float(screening_tolerance)
        if self._method in _CORRELATED_METHODS:
            if self._screening_tolerance != 0:
                raise ValueError(
                    "canonical correlated methods require screening_tolerance=0"
                )
        elif self._screening_tolerance <= 0.0:
            raise ValueError("screening_tolerance must be positive")
        if (
            self._method in _CORRELATED_METHODS
            and self._precision_mode != _native.PRECISION_FP64
        ):
            raise ValueError("canonical correlated methods require precision='fp64'")

    def _bind_library_and_transport(
        self,
        *,
        selected_library: typing.Any,
        device: str,
        basis: typing.Any,
        auxiliary_basis: typing.Any,
        correlation_auxiliary_basis: typing.Any = None,
        basis_representation: str,
        resolve_orbital_name: bool,
        resolve_auxiliary_name: bool,
        resolve_correlation_auxiliary_name: bool = False,
        ccsd_energy_tolerance: float,
        ccsd_residual_tolerance: float,
        _correlation_convergence_budget: typing.Any,
        _correlation_preconvergence: str | None,
    ) -> tuple[typing.Any, typing.Any]:
        """Load the native shared library, resolve built-in basis names, and probe correlated transports."""
        self._library = (
            selected_library
            if selected_library is not None
            else _native.load_library(device=device, device_id=self._device_id)
        )
        if (
            resolve_orbital_name
            or resolve_auxiliary_name
            or resolve_correlation_auxiliary_name
        ):
            from ._basis_builtin import resolve_record

            if resolve_orbital_name:
                basis = resolve_record(self._library, basis, basis_representation)
            if resolve_auxiliary_name:
                auxiliary_basis = resolve_record(
                    self._library, auxiliary_basis, basis_representation
                )
            if resolve_correlation_auxiliary_name:
                correlation_auxiliary_basis = resolve_record(
                    self._library, correlation_auxiliary_basis, basis_representation
                )
        self._basis = basis
        self._auxiliary_basis = auxiliary_basis
        self._correlation_auxiliary_basis = correlation_auxiliary_basis
        if self._method in _COUPLED_CLUSTER_METHODS:
            from ._correlation_convergence import convergence_limits

            limits = convergence_limits(
                _correlation_convergence_budget, library=self._library
            )
            for name, value in (
                ("ccsd_energy_tolerance", ccsd_energy_tolerance),
                ("ccsd_residual_tolerance", ccsd_residual_tolerance),
            ):
                if value > limits[name]:
                    raise ValueError(
                        f"{name} must be finite, positive, and <= {limits[name]:g}"
                    )
        if _correlation_preconvergence is not None:
            query = getattr(
                self._library, "generativeqc_correlation_execution_version_v1", None
            )
            if query is not None:
                query.argtypes, query.restype = [], ctypes.c_uint32
            if query is None or query() != 1:
                raise NotImplementedError(
                    "native library lacks correlated preconvergence transport"
                )
            self._correlation_preconvergence = _correlation_preconvergence
            if (
                getattr(
                    self._library,
                    "generativeqc_calculation_get_cc_precision_v1",
                    None,
                )
                is None
            ):
                raise NotImplementedError(
                    "native library lacks correlated FP32 telemetry"
                )
        from ._context_owner import ContextOwner

        self._singlepoint_context = (
            ContextOwner(self._library)
            if self._method in (_native.METHOD_GFN1_XTB, _native.METHOD_GFN2_XTB)
            else None
        )
        if self._correlation_convergence_budget is not None:
            query = getattr(
                self._library, "generativeqc_correlation_convergence_version_v1", None
            )
            if query is None:
                raise NotImplementedError(
                    "native library lacks correlated convergence transport"
                )
            query.argtypes, query.restype = [], ctypes.c_uint32
            if query() != 1:
                raise NotImplementedError(
                    "unsupported native correlated convergence transport"
                )
            if (
                self._method == _native.METHOD_DF_RCCSD_T
                and getattr(
                    self._library, "generativeqc_calculation_get_cc_precision_v1", None
                )
                is None
            ):
                raise NotImplementedError(
                    "native library lacks correlated FP32 telemetry"
                )
        return basis, auxiliary_basis

    def _finalize_execution_configuration(
        self,
        *,
        method: typing.Any,
        auxiliary_basis: typing.Any,
        density_fitting_mode: int,
        device: str,
        target_accuracy: TargetAccuracy | None,
        energy_tolerance: float | None,
        density_tolerance: float | None,
        intrinsic_df_rccsdt: bool,
        unrestricted_correlated: bool,
        precision_modes: dict[str, int],
        _execution_selector: typing.Callable[..., None] | None,
    ) -> None:
        """Initialize execution capabilities and run any unpublished precision-selection callback."""
        execution_arguments = {
            "method": method,
            "auxiliary_basis": auxiliary_basis,
            "density_fitting_mode": density_fitting_mode,
            "device": device,
            "target_accuracy": target_accuracy,
            "energy_tolerance": energy_tolerance,
            "density_tolerance": density_tolerance,
            "intrinsic_df_rccsdt": intrinsic_df_rccsdt,
            "unrestricted_correlated": unrestricted_correlated,
        }
        model_attributes = self.__dict__.copy() if _execution_selector else None
        self._initialize_execution(**execution_arguments)
        self._enable_cpu_split_nonlocal_second_order()
        if _execution_selector is not None:

            def configure_execution(
                precision: str,
                controls: dict[str, float],
                budget: typing.Any = None,
            ) -> None:
                """Validate an unpublished execution against the same resolved model.

                No geometry or native workspace exists during construction. Each
                attempt starts from the model snapshot, including unresolved
                automatic guesses, rather than mutating a published calculator.
                Failed admission restores the previous complete configuration.
                """
                mode = precision_modes[precision]
                for name, value in controls.items():
                    if (
                        name
                        not in {
                            "energy_tolerance",
                            "density_tolerance",
                            "screening_tolerance",
                        }
                        or not np.isfinite(value)
                        or value <= 0
                    ):
                        raise ValueError(
                            "execution controls must be finite and positive"
                        )
                previous = self.__dict__.copy()
                selected_controls = {
                    name: controls.get(name, getattr(self, "_" + name))
                    for name in (
                        "energy_tolerance",
                        "density_tolerance",
                        "screening_tolerance",
                    )
                }
                try:
                    self.__dict__.clear()
                    self.__dict__.update(model_attributes)
                    self._precision_mode = mode
                    self._application_precision_budget = budget
                    for name, value in selected_controls.items():
                        setattr(self, "_" + name, value)
                    self._initialize_execution(
                        **{
                            **execution_arguments,
                            "energy_tolerance": self._energy_tolerance,
                            "density_tolerance": self._density_tolerance,
                        }
                    )
                    self._enable_cpu_split_nonlocal_second_order()
                except BaseException:
                    self.__dict__.clear()
                    self.__dict__.update(previous)
                    raise

            _execution_selector(self, configure_execution)

    def _enable_cpu_split_nonlocal_second_order(self) -> None:
        """Admit CPU composite second-order (e.g. wB97M-V) with separate nonlocal_grid.

        Kept as a distinct helper rather than overriding ``_initialize_execution``
        so mixin method ownership stays unambiguous for static admission audits.
        """
        if (
            self._device_name == "cpu"
            and self._composite_rks_second_order
            and self._ks_options is not None
            and self._ks_options.has_separate_nonlocal_grid
            and self._precision_mode == _native.PRECISION_FP64
            and self._automatic_libxc_name is None
            and self._dispersion_method_ir is None
            and not self._capabilities.supported_second_order
        ):
            second_order_basis = self._basis is not None and (
                isinstance(self._basis, str)
                or (
                    isinstance(self._basis, BasisSet)
                    and all(
                        shell.angular_momentum <= 3
                        for element in self._basis.elements
                        for shell in element.shells
                    )
                )
                or (
                    not isinstance(self._basis, BasisSet)
                    and not isinstance(self._basis, str)
                    and all(shell.angular_momentum <= 3 for shell in self._basis)
                )
            )
            if second_order_basis:
                self._capabilities = replace(
                    self._capabilities,
                    supported_second_order=frozenset(("hvp", "hessian")),
                    second_order_backend="composite_cpu",
                    second_order_options=frozenset(
                        (
                            "integral_budget_bytes",
                            "grid_budget_bytes",
                            "output_budget_bytes",
                            "solver_options",
                            "max_nonlocal_pairs",
                        )
                    ),
                )

        if not hasattr(self, "_capabilities"):
            return

        def _periodic_dft_admitted() -> bool:
            if (
                self._capabilities.family != "density_functional"
                or self._precision_mode != _native.PRECISION_FP64
                or self._ks_options is None
                or getattr(self._ks_options, "user_expression", None) is not None
            ):
                return False
            if (
                self._device_name == "cuda"
                and not self._native_periodic_dft_cuda_available()
            ):
                return False
            if self._device_name not in {"cpu", "cuda"}:
                return False
            expected_spin = (
                "polarized"
                if self._method
                in (
                    _native.METHOD_LDA_UKS,
                    _native.METHOD_PBE_UKS,
                    _native.METHOD_R2SCAN_UKS,
                )
                else "unpolarized"
            )
            if self._ks_options.method_ir.spin != expected_spin:
                return False
            if self._ks_options.scf_domain not in (
                "semilocal-scaled-v1/pbe-spin-c2-1e-18",
                "b3lyp-vwn-rpa-tail-v1/density-vacuum-1e-18",
                "libxc-7.0/work-semilocal-v1",
                "libxc-7.0/work-density-only-v1",
            ):
                return False
            plan = self._ks_options.execution_plan
            if plan.nonlocal_correlation is not None:
                return False
            semilocal_omega = float(plan.semilocal.functional.range_omega or 0.0)
            if len(plan.exchange) == 0:
                if semilocal_omega != 0.0:
                    return False
            elif len(plan.exchange) == 1:
                ex = plan.exchange[0]
                if not (
                    _canonical_periodic_hse06_ir(self._ks_options.method_ir)
                    or (
                        ex.operator == "full-range"
                        and semilocal_omega == 0.0
                        and 0.0 < float(ex.coefficient) <= 1.0
                    )
                ):
                    return False
            else:
                return False
            if self._dispersion_method_ir is not None:
                from generativeqc_compiler.method import (
                    D3Spec,
                    D4Spec,
                    DispersionCorrectionPrimitive,
                )

                from ._named_ks import select_named_program

                prims = self._dispersion_method_ir.primitives
                disp_prims = [
                    p for p in prims if isinstance(p, DispersionCorrectionPrimitive)
                ]
                # Admit only a single D3/D4 dispersion correction on top of the
                # electronic MethodIR (excluding gCP, SRB, PT2, or composite 3c).
                if (
                    len(disp_prims) != 1
                    or len(prims) != len(self._ks_options.method_ir.primitives) + 1
                    or not isinstance(disp_prims[0].specification, (D3Spec, D4Spec))
                ):
                    return False
                backend_id = (
                    _native.BACKEND_CUDA
                    if self._device_name == "cuda"
                    else _native.BACKEND_CPU_REFERENCE
                )
                if (
                    select_named_program(
                        self._library, self._dispersion_method_ir, backend_id
                    )
                    is None
                ):
                    return False
            return True

        _is_periodic_dft = _periodic_dft_admitted()
        if (
            self._method == _native.METHOD_GFN2_XTB
            and (
                self._device_name == "cpu"
                or (
                    self._device_name == "cuda"
                    and self._native_periodic_gfn2_cuda_available()
                )
            )
        ) or _is_periodic_dft:
            from .periodic import PeriodicCapabilities

            _is_periodic_hybrid = (
                _is_periodic_dft
                and self._ks_options is not None
                and bool(self._ks_options.execution_plan.exchange)
            )
            _is_periodic_only_hse06 = (
                _is_periodic_dft
                and self._ks_options is not None
                and _canonical_periodic_hse06_ir(self._ks_options.method_ir)
            )
            cap_updates: dict[str, typing.Any] = {
                "periodic": PeriodicCapabilities(
                    supported=True,
                    supported_dimensionalities=frozenset({3}),
                    supported_properties=frozenset({"energy", "forces", "stress"}),
                    supported_backends=frozenset({self._device_name}),
                    supports_gamma_only=True,
                    supports_kpoints=(
                        _is_periodic_dft
                        and getattr(
                            self._library,
                            "generativeqc_system_set_periodic_kpoints_v1",
                            None,
                        )
                        is not None
                    ),
                    supports_metallic_occupations=(
                        _is_periodic_dft
                        and getattr(
                            self._library,
                            "generativeqc_system_set_periodic_smearing_v1",
                            None,
                        )
                        is not None
                    ),
                    supports_exact_exchange=_is_periodic_hybrid,
                ),
            }
            if _is_periodic_only_hse06:
                # Screened HSE06 is currently admitted for periodic Cells only; do not
                # falsely advertise molecular energy/forces on capabilities.
                cap_updates["supported_properties"] = frozenset()
                cap_updates["supported_second_order"] = frozenset()
            self._capabilities = replace(self._capabilities, **cap_updates)

    def _native_periodic_dft_cuda_available(self) -> bool:
        """Query the loaded native library for CUDA runtime support before advertising periodic CUDA DFT."""
        if (
            getattr(self._library, "generativeqc_system_create_periodic_v1", None)
            is None
        ):
            return False
        context = ctypes.c_void_p()
        try:
            ctx_desc = self._context_descriptor()
            return (
                self._library.generativeqc_context_create(
                    ctypes.byref(ctx_desc), ctypes.byref(context)
                )
                == _native.STATUS_SUCCESS
            )
        finally:
            if context.value:
                self._library.generativeqc_context_destroy(context)

    def _native_periodic_gfn2_cuda_available(self) -> bool:
        """Query the loaded native library for periodic GFN2-xTB CUDA runtime support."""
        create_periodic = getattr(
            self._library, "generativeqc_system_create_periodic_v1", None
        )
        if create_periodic is None:
            return False
        context = ctypes.c_void_p()
        system = ctypes.c_void_p()
        calculation = ctypes.c_void_p()
        try:
            ctx_desc = self._context_descriptor()
            if (
                self._library.generativeqc_context_create(
                    ctypes.byref(ctx_desc), ctypes.byref(context)
                )
                != _native.STATUS_SUCCESS
            ):
                return False
            atom_array = (_native.AtomDescriptor * 1)(
                _native.AtomDescriptor(2, 0.0, 0.0, 0.0)
            )
            sys_desc = _native.SystemDescriptor(
                ctypes.sizeof(_native.SystemDescriptor),
                _native.ABI_VERSION,
                atom_array,
                1,
                None,
                0,
                None,
                0,
                0,
                1,
                _native.BASIS_CARTESIAN,
            )
            periodic_desc = _native.PeriodicSystemDescriptorV1(
                ctypes.sizeof(_native.PeriodicSystemDescriptorV1),
                _native.ABI_VERSION,
                ctypes.pointer(sys_desc),
                (ctypes.c_double * 9)(6.0, 0.0, 0.0, 0.0, 6.0, 0.0, 0.0, 0.0, 6.0),
                (ctypes.c_uint8 * 3)(1, 1, 1),
                (ctypes.c_uint8 * 5)(0, 0, 0, 0, 0),
            )
            if (
                create_periodic(
                    context, ctypes.byref(periodic_desc), ctypes.byref(system)
                )
                != _native.STATUS_SUCCESS
            ):
                return False
            method_desc = self._method_descriptor()
            return (
                self._library.generativeqc_calculation_prepare(
                    context,
                    system,
                    ctypes.byref(method_desc),
                    ctypes.byref(calculation),
                )
                == _native.STATUS_SUCCESS
            )
        finally:
            if calculation.value:
                self._library.generativeqc_calculation_destroy(calculation)
            if system.value:
                self._library.generativeqc_system_destroy(system)
            if context.value:
                self._library.generativeqc_context_destroy(context)

    def _checked_public_second_order_atoms(
        self,
        atoms: Iterable[Atom | tuple[str | int, Sequence[float]]],
        *,
        multiplicity: int,
        endpoint: str,
    ) -> tuple[Atom, ...]:
        """Validate atoms for public second-order endpoints, admitting CPU split nonlocal_grid."""
        from .periodic import _reject_unadmitted_periodic_system

        _reject_unadmitted_periodic_system(
            atoms,
            method_name=getattr(self, "_method_name", "<unknown>"),
            capabilities=getattr(self, "_capabilities", None),
            operation=endpoint,
        )
        if (
            getattr(self, "_device_name", None) == "cpu"
            and getattr(self, "_composite_rks_second_order", False)
            and self._ks_options is not None
            and self._ks_options.has_separate_nonlocal_grid
            and endpoint in self._capabilities.supported_second_order
        ):
            if multiplicity != 1 and self._ks_options.method_ir.spin != "polarized":
                raise NotImplementedError(
                    "RKS requires multiplicity=1; open-shell second order requires "
                    "an admitted polarized graph"
                )
            native_atoms = tuple(Atom.from_value(atom) for atom in atoms)
            if not native_atoms:
                raise ValueError("at least one atom is required")
            return native_atoms
        return self._checked_rks_second_order_atoms(
            atoms, multiplicity=multiplicity, endpoint=endpoint
        )

    @property
    def initial_guess(self) -> InitialGuessSpec | None:
        """Resolved guarded cold-start candidate; native CPU admission is per item."""
        return self._initial_guess

    @property
    def capabilities(self) -> MethodCapabilities:
        """Report capabilities for the selected backend/basis execution context.

        Additional single-point electronic analyses are listed separately by
        ``supported_electronic_properties``; they are not native output flags.
        """
        return self._capabilities

    @property
    def supported_electronic_properties(self) -> frozenset[str]:
        """List opt-in single-point analyses available in this native library.

        Actual admission additionally requires all-electron HF/KS inputs and
        no explicit resource budget. Analysis follows the calculator's CPU/CUDA
        device; these selectors are not native batch output flags.
        """
        if self._capabilities.family in (
            "hartree_fock",
            "density_functional",
        ) and hasattr(self._library, "generativeqc_calculation_execute_density_v1"):
            from ._electronic_properties import PROPERTY_NAMES

            return PROPERTY_NAMES
        return frozenset()

    @property
    def second_order_capabilities(self) -> frozenset[str]:
        """Qualified public second-order endpoints for this execution context."""
        return self._capabilities.supported_second_order

    @property
    def method_ir(self) -> typing.Any:
        """Resolved full KS MethodIR, including an external D3 correction when present."""
        if self._dispersion_method_ir is not None:
            return self._dispersion_method_ir
        return None if self._ks_options is None else self._ks_options.method_ir

    @property
    def ks_options(self) -> typing.Any:
        """Resolved immutable KS model, or None for another method family."""
        return self._ks_options

    @property
    def profile_diagnostics(self) -> dict:
        """Report official/local/portable selection and incompatible-cache reasons."""
        import copy

        return copy.deepcopy(
            getattr(
                self._library,
                "_generativeqc_profile_diagnostics",
                {
                    "source": "cpu",
                    "identity": None,
                    "target": None,
                    "kernels": [],
                    "dft_schedules": [],
                    "rejected": [],
                },
            )
        )

    def basis_metadata(
        self, atoms: typing.Any, *, charge: typing.Any = 0, multiplicity: typing.Any = 1
    ) -> typing.Any:
        """Resolve complete orbital/auxiliary scientific identities for this model."""
        return self._basis_metadata_from_snapshot(
            atoms, charge=charge, multiplicity=multiplicity
        )

    def resolved_model(
        self, atoms: typing.Any, *, charge: typing.Any = 0, multiplicity: typing.Any = 1
    ) -> ResolvedModel:
        """Resolve the scientific HF or canonical correlated model identity.

        Unlike a prepared-plan signature, this identity excludes execution
        backend, iteration tolerances, screening and schedules. Fitting and its
        actual auxiliary basis remain mathematical choices. This method only
        resolves compact basis metadata; it performs no integral/SCF work.
        """
        if self._method not in (*_HF_METHODS, *_CORRELATED_METHODS):
            raise NotImplementedError("accuracy model is unavailable for this method")
        atoms = tuple(Atom.from_value(atom) for atom in atoms)
        self._preflight_hf_basis(atoms)
        metadata = self.basis_metadata(atoms, charge=charge, multiplicity=multiplicity)
        from .ecp import resolve_ecp

        if any(resolve_ecp(self._basis, atoms)[0]):
            # ResolvedModel currently encodes an all-electron Hamiltonian.
            # Do not label a core-replaced calculation as that different model.
            raise NotImplementedError(
                "ECP accuracy model resolution is not implemented"
            )
        return resolve_model_identity(
            ModelResolutionInput(
                method_id=self._method,
                representation=self._representation_name,
                basis_metadata=metadata,
                geometry=atoms,
                charge=int(charge),
                multiplicity=int(multiplicity),
                density_fitting=(
                    self._density_fitting_mode != _native.DENSITY_FITTING_NONE
                ),
                density_fitting_relative_threshold=(
                    self._density_fitting_relative_threshold
                ),
                full_df_reference=self._density_fitting_mode
                == _native.DENSITY_FITTING_FULL_CUDA,
                frozen_core=self._resolve_frozen_core((atoms,)),
            )
        )

    def basis_capability_report(
        self,
        atoms: Iterable[Atom | tuple[str | int, Sequence[float]]],
        *,
        compute_forces: bool = True,
    ) -> dict[str, typing.Any]:
        """Inspect all basis-operator requirements without native execution.

        Checks use this calculator's backend, representation and linked
        auxiliary consumer, exactly as calculation preflight does. Both values
        and first nuclear derivatives are inspected unless ``compute_forces``
        is false. DFT additionally inspects its required spatial AO jets.
        Orbital DF indices use the fitting backend, which can differ from the
        backend evaluating orbital one-electron operators.

        ``eligible`` describes basis operators only: it does not qualify SCF,
        correlation amplitudes, orbital response, force contractions, resource
        bounds or numerical accuracy. No integrals, device probes or shell
        truncation are performed. GFN2-xTB has an intrinsic basis and reports
        ``applicable=False`` with no Gaussian checks.
        """
        atoms = tuple(Atom.from_value(atom) for atom in atoms)
        if not atoms:
            raise ValueError("at least one atom is required")
        if self._method in (_native.METHOD_GFN1_XTB, _native.METHOD_GFN2_XTB):
            return {
                "applicable": False,
                "eligible": True,
                "checks": [],
                "reasons": [],
            }
        checks = []
        derivative_orders = (0, 1) if compute_forces else (0,)
        auxiliary_backend = self._density_fitting_backend()
        orbital_operators = ["overlap", "kinetic", "nuclear_attraction"]
        if not self._full_df_basis_consumer("df_three_center"):
            orbital_operators.append("eri")
        if self._auxiliary_basis is not None:
            orbital_operators.append("df_three_center")
        if self._capabilities.family == "density_functional":
            orbital_operators.append("ao")
        for role, basis, operators in (
            (
                "orbital",
                self._basis,
                tuple(orbital_operators),
            ),
            ("auxiliary", self._auxiliary_basis, ("df_metric", "df_three_center")),
            (
                "auxiliary",
                getattr(self, "_correlation_auxiliary_basis", None),
                ("df_metric", "df_three_center"),
            ),
        ):
            if basis is None:
                continue
            for operator in operators:
                # GGA energies consume first AO jets even when nuclear forces
                # are unavailable. LDA requires only AO values; integral
                # derivatives remain controlled by the requested observable.
                orders = derivative_orders
                if operator == "ao":
                    orders = (self._ks_options.ao_order,)
                for order in orders:
                    checks.append(
                        basis_capability(
                            basis,
                            atoms,
                            backend=auxiliary_backend
                            if operator in ("df_metric", "df_three_center")
                            else self._device_name,
                            operator=operator,
                            derivative_order=order,
                            role=role,
                            representation=basis.representation
                            if isinstance(basis, BasisSet)
                            else self._representation_name,
                            consumer=self._auxiliary_basis_consumer(operator, order)
                            if role == "auxiliary"
                            else self._full_df_basis_consumer(operator, order),
                        )
                    )
        reasons = [reason for check in checks for reason in check["reasons"]]
        return {
            "applicable": True,
            "eligible": not reasons,
            "checks": checks,
            "reasons": reasons,
        }

    def estimate_resources(
        self,
        systems: typing.Any,
        *,
        charges: typing.Any = None,
        multiplicities: typing.Any = None,
        budget: typing.Any = None,
        properties: Iterable[str] | None = None,
        kpoints: KPointSampling | None = None,
        occupations: OccupationMetadata | None = None,
    ) -> typing.Any:
        """Dry-run the active scientific inputs; no solve or warm-state mutation.

        Accepts either finite molecular atom batches or periodic ``Cell`` input(s)
        (a single ``Cell`` or a sequence of ``Cell`` objects) on admitted periodic
        methods, honoring optional ``kpoints`` and ``occupations`` sampling.

        Optional direct all-electron CPU semilocal forces reserve their workspace
        only when explicitly requested in ``properties``. Ordinary native Direct
        CPU PBE0/B3LYP and qualified named CUDA corrections and hybrids can plan
        explicit energy separately; those energy-only batches cannot replay forces.
        """
        from generative_compiler.common.resources import ResourceBudget

        from .periodic import (
            Cell,
            _normalize_batch_systems,
            _reject_unadmitted_periodic_system,
        )
        from .resources_planning import plan_resources

        periodic_cells: tuple[Cell, ...] | None = None
        if isinstance(systems, Cell):
            _reject_unadmitted_periodic_system(
                systems,
                method_name=self._method_name,
                capabilities=self._capabilities,
                operation="estimate_resources",
            )
            periodic_cells = (systems,)
        else:
            systems, periodic_cells = _normalize_batch_systems(
                systems,
                method_name=self._method_name,
                capabilities=self._capabilities,
                operation="estimate_resources",
            )

        budget = self._resource_budget if budget is None else budget
        if periodic_cells is not None:
            from ._resources_periodic import periodic_resource_request

            count = len(periodic_cells)
            resolved_charges = None if charges is None else tuple(charges)
            resolved_mults = None if multiplicities is None else tuple(multiplicities)
            if resolved_charges is not None and len(resolved_charges) != count:
                raise ValueError("charges and multiplicities must match the batch size")
            if resolved_mults is not None and len(resolved_mults) != count:
                raise ValueError("charges and multiplicities must match the batch size")
            request = periodic_resource_request(
                self,
                periodic_cells,
                charges=resolved_charges,
                multiplicities=resolved_mults,
                properties=properties,
                kpoints=kpoints,
                occupations=occupations,
            )
            return plan_resources(
                (request,),
                ResourceBudget() if budget is None else budget,
                library=self._library,
            )

        if kpoints is not None:
            raise ValueError(
                "kpoints can only be specified for periodic Cell calculations"
            )
        if occupations is not None:
            raise ValueError(
                "occupations can only be specified for periodic Cell calculations"
            )
        count = len(systems)
        charges = tuple(0 for _ in range(count)) if charges is None else tuple(charges)
        multiplicities = (
            tuple(1 for _ in range(count))
            if multiplicities is None
            else tuple(multiplicities)
        )
        if len(charges) != count or len(multiplicities) != count:
            raise ValueError("charges and multiplicities must match the batch size")
        effective_ks_options = self._effective_ks_options(
            systems,
            charges=charges,
            multiplicities=multiplicities,
        )
        requests = [
            self._resource_request(
                systems,
                charges=charges,
                multiplicities=multiplicities,
                ks_options=effective_ks_options,
                properties=properties,
            )
        ]
        dispersion_request = self._dispersion_resource_request(systems, requests[0])
        if dispersion_request is not None:
            requests.append(dispersion_request)
        return plan_resources(
            tuple(requests),
            ResourceBudget() if budget is None else budget,
            library=self._library,
        )

    def prepare_batch(
        self,
        systems: Sequence[Cell | Iterable[Atom | tuple[str | int, Sequence[float]]]],
        *,
        charges: Sequence[int] | None = None,
        multiplicities: Sequence[int] | None = None,
        warm_start: bool = True,
        shell_class_profiling: bool = False,
        inactive_eigensolver_profiling: bool = False,
        ks_export: bool = True,
        resource_plan: typing.Any = None,
        host_resources: HostResources | None = None,
        host_hessian_workspace_bytes: int | None = None,
        _hessian_request: typing.Any = None,
        _resource_properties: frozenset[str] | None = None,
    ) -> typing.Any:  # Return annotation is deferred to avoid an import cycle.
        """Prepare a persistent native ragged batch for repeated execution.

        The profiling options are CUDA performance diagnostics and should
        remain disabled during normal endpoint timing.

        CPU DFT callers may set ``ks_export=False`` for energy-only execution
        without a stationary derivative snapshot. Such batches reject forces
        and cannot supply Hessian/response consumers; ordinary SCF gates remain.
        ``host_resources`` additionally reserves against a shared modeled host
        cap for a native CPU DF-J resource plan.

        Systems, charges and multiplicities use :ref:`python-batch-values`.
        Preparation validates/copies system data into a separately owned plan.
        Unsupported batch contexts raise NotImplementedError; validation,
        native and resource failures propagate. Close the returned plan or use
        it as a context manager. It is not concurrently re-entrant.
        With ``host_resources``, ``host_hessian_workspace_bytes`` reserves one
        shared derivative workspace for a linked Direct CPU KS fleet. This
        mode admits energy replay and Hessian-vector products, not forces.
        Admitted FP64 CUDA LDA/PBE plans with ``initial_guess=None`` can share
        host capacity across prepared fleets. For both Direct and fitted plans,
        force replay requires an energy-and-forces plan admitted by the linked
        stationary force provider.
        Qualified FP64 CPU Direct/DF r2SCAN-3c Hcore plans can share a complete
        KS plus D4/gCP host lease. Force replay requires an energy-and-forces
        plan admitted by the linked stationary force provider.
        See :ref:`python-batch-errors` and :ref:`python-batch-ownership`."""

        if getattr(self, "_provider_initialization_intent", None) is not None:
            raise NotImplementedError(
                "provider initialization intent does not admit batch execution"
            )
        if not self._capabilities.supports_batch:
            raise NotImplementedError(
                f"method {self._method_name!r} does not support prepared batches"
            )

        from .batch import PreparedBatch

        return PreparedBatch(
            self,
            systems,
            charges=charges,
            multiplicities=multiplicities,
            warm_start=warm_start,
            shell_class_profiling=shell_class_profiling,
            inactive_eigensolver_profiling=inactive_eigensolver_profiling,
            ks_export=ks_export,
            resource_plan=resource_plan,
            host_resources=host_resources,
            host_hessian_workspace_bytes=host_hessian_workspace_bytes,
            _hessian_request=_hessian_request,
            _resource_properties=_resource_properties,
        )

    def batch_singlepoint(
        self,
        systems: Sequence[Iterable[Atom | tuple[str | int, Sequence[float]]]],
        *,
        charges: Sequence[int] | None = None,
        multiplicities: Sequence[int] | None = None,
        strict: bool = False,
        properties: Iterable[str] | None = None,
    ) -> typing.Any:
        """Execute a one-shot native ragged batch and return per-system status.

        Systems are ragged Bohr-coordinate atom sequences. Energies use Hartree;
        force arrays use Hartree/Bohr. ``strict=False`` returns failed item
        statuses alongside successes; ``strict=True`` raises on any item failure.
        As in ``PreparedBatch.execute``, omit ``properties`` for method defaults,
        pass ``("energy",)`` to skip forces or request ``("energy", "forces")``
        for analytic forces on supported methods.
        The temporary prepared plan closes before return, while result arrays
        remain valid. Whole-call preparation/native errors always propagate.
        See :ref:`python-batch-values` and :ref:`python-batch-errors`."""

        # Planning and execution must see the same outputs, even for iterators.
        if isinstance(properties, (str, bytes)):
            raise TypeError("properties must be an iterable of property names")
        requested = None if properties is None else frozenset(properties)
        with self.prepare_batch(
            systems,
            charges=charges,
            multiplicities=multiplicities,
            warm_start=False,
            _resource_properties=requested,
        ) as batch:
            return batch.execute(strict=strict, properties=requested)

    def hessian_vector_product(
        self,
        atoms: Cell | Iterable[Atom | tuple[str | int, Sequence[float]]],
        direction: typing.Any,
        *,
        charge: int = _UNSET,
        multiplicity: int = _UNSET,
        cache: typing.Any = ".artifacts",
        integral_budget_bytes: int = 64 << 20,
        solver_options: typing.Any = None,
        grid_budget_bytes: int | None = None,
        max_nonlocal_pairs: int = 2_000_000_000,
        max_eri_primitives: int | None = None,
        max_map_terms: int | None = None,
        numeric_budget_bytes: int | None = None,
        response_budget_bytes: int | None = None,
    ) -> typing.Any:
        """Compute a bounded analytic Cartesian semilocal or hybrid HVP.

        CPU LDA/PBE require Direct all-electron FP64. UKS, spherical AOs and
        named uncut two-body PBE-D3(BJ) require the exact linked native CPU
        owner. Only bare Cartesian RKS may use the bounded compatibility path
        in older inventories.
        CUDA admits canonical FP64 LDA/PBE/PBE0/B3LYP RKS/UKS with direct
        integrals or cutoff-separated CUDA DF, with or without scalar ECP.
        Cartesian or spherical AOs require a matching linked AOT inventory.
        Qualified catalog D3/D4 models add their native analytic corrections.
        Qualified PBE0 RKS and B3LYP RKS/UKS compositions also admit spherical
        AOs on CPU with direct all-electron FP64 and full-range exchange in (0, 1].
        Their uncut two-body D3(BJ) correction is added exactly once, without
        another electronic response solve. Its simultaneous workspace uses
        ``dispersion_memory_budget_bytes`` from construction.
        Canonical B3LYP uses a linked native CPU owner for response, moving-grid
        assembly and D3 composition, without runtime compilation. Missing B3LYP
        closure fails before SCF. The default Hessian inventory also links
        canonical all-electron PBE0 RKS/UKS, bare and named D3(BJ). Only exact B3LYP
        also admits scalar ECPs, subject to the native operator and resource bounds.
        With ``solver_options=None`` its physical
        response gates are rtol=1e-10 and atol=1e-12; explicit solver options are
        honored without weakening their gates. ``cache`` is unused by this path.
        Canonical WB97M-V also admits UKS, CUDA, spherical AOs, DF and scalar
        semilocal ECPs. CUDA differentiates the actual primary and fitted-LR
        metric branches, including separated rank truncations; CPU DF still
        requires full rank and exact LR exchange. CUDA Hessian numerics,
        including grid/DF/ECP AD and coupled response, remain in linked native C++/CUDA code. A
        build-time Hessian AOT package is required; Python, CuPy and runtime
        compilation are not numerical dependencies. ``cache`` is retained for
        other CPU/development implementations and is unused by CUDA AOT.
        Unsupported resources never select host AD.
        The integral budget bounds generated second-order integral work;
        response/provider diagnostics remain separately reported.
        ``max_eri_primitives`` optionally replaces the native CPU default of
        100,000,000 first-plus-curvature nuclear ERI primitive visits for the
        whole request. It is a work cap, not a byte/time or induced-Fock bound,
        and is rejected for other execution paths rather than ignored.
        ``max_map_terms`` overrides the separate native CPU contraction and
        assembly work cap (default ``2**40``). It changes neither the chosen
        quadrature nor the response, byte, primitive or D3 limits. Other
        execution paths reject this control.
        For the linked native CPU owner, ``numeric_budget_bytes`` and
        ``response_budget_bytes`` bound aggregate derivative storage and its
        response subreservation (default ``response_budget_bytes`` is 128 MiB;
        when ``numeric_budget_bytes`` is omitted it auto-sizes to at least
        512 MiB and enough to cover the active sub-budgets). Inspect
        ``capabilities.second_order_backend`` and
        ``capabilities.second_order_options`` to discover which execution route
        and keyword arguments are accepted without probing private attributes.
        They do not bound process RSS or relax any scientific or work gate.

        ``direction`` must be finite real with shape ``(natoms, 3)``.
        Return a detached response record whose ``value`` has that shape;
        the Cartesian Hessian uses Hartree/Bohr squared. Invalid directions,
        failed response solves and exceeded budgets raise before publication.
        For periodic :class:`Cell` inputs on methods with analytic periodic
        forces, evaluates an unprojected fixed-cell centered directional
        difference of native analytic periodic forces and rejects molecular-only
        derivative resource controls.
        See :ref:`python-calculation-values` and :ref:`python-calculation-errors`."""
        from .periodic import Cell as PeriodicCellType

        if isinstance(atoms, PeriodicCellType):
            if (
                max_eri_primitives is not None
                or max_map_terms is not None
                or numeric_budget_bytes is not None
                or response_budget_bytes is not None
                or grid_budget_bytes is not None
                or solver_options is not None
                or integral_budget_bytes != (64 << 20)
                or max_nonlocal_pairs != 2_000_000_000
            ):
                raise NotImplementedError(
                    "molecular derivative resource/solver controls are not supported "
                    "for periodic Cell HVP evaluation"
                )
            self._validate_periodic_request(
                atoms,
                charge=charge,
                multiplicity=multiplicity,
                requested_properties=frozenset({"energy", "forces"}),
                operation="hvp",
            )
            from .phonons import compute_periodic_hvp

            return compute_periodic_hvp(self, atoms, direction)

        if charge is _UNSET:
            charge = 0
        if multiplicity is _UNSET:
            multiplicity = 1

        from ._native_hessian import checked_direction

        native_atoms = self._checked_public_second_order_atoms(
            atoms, multiplicity=multiplicity, endpoint="hvp"
        )
        vector = checked_direction(direction, len(native_atoms))
        if max_eri_primitives is not None and not getattr(
            self, "_native_cpu_second_order", False
        ):
            raise NotImplementedError(
                "max_eri_primitives requires the linked native CPU Hessian owner"
            )
        if max_map_terms is not None and not getattr(
            self, "_native_cpu_second_order", False
        ):
            raise NotImplementedError(
                "max_map_terms requires the linked native CPU Hessian owner"
            )
        if (
            numeric_budget_bytes is not None or response_budget_bytes is not None
        ) and not getattr(self, "_native_cpu_second_order", False):
            raise NotImplementedError(
                "numeric_budget_bytes and response_budget_bytes require the linked native CPU Hessian owner"
            )
        if getattr(self, "_native_cpu_second_order", False):
            from ._native_cpu_hessian import run_native_cpu

            resolved_grid_budget = (
                (128 << 20) if grid_budget_bytes is None else grid_budget_bytes
            )
            return run_native_cpu(
                self,
                native_atoms,
                charge=charge,
                multiplicity=multiplicity,
                direction=vector,
                max_eri_primitives=max_eri_primitives,
                max_map_terms=max_map_terms,
                numeric_budget_bytes=numeric_budget_bytes,
                response_budget_bytes=response_budget_bytes,
                integral_budget_bytes=integral_budget_bytes,
                grid_budget_bytes=resolved_grid_budget,
                solver_options=solver_options,
            )
        if self._cuda_rks_second_order:
            from ._native_hessian import run_native_cuda

            resolved_grid_budget = (
                (1 << 30) if grid_budget_bytes is None else grid_budget_bytes
            )
            return run_native_cuda(
                self,
                native_atoms,
                charge=charge,
                multiplicity=multiplicity,
                direction=vector,
                integral_budget_bytes=integral_budget_bytes,
                grid_budget_bytes=resolved_grid_budget,
                max_nonlocal_pairs=max_nonlocal_pairs,
                solver_options=solver_options,
            )
        if self._composite_rks_second_order:
            from .composite_rks_hessian import composite_rks_hvp

            resolved_grid_budget = (
                (2 << 30) if grid_budget_bytes is None else grid_budget_bytes
            )
            return self._run_public_rks_second_order(
                native_atoms,
                charge=charge,
                multiplicity=multiplicity,
                cache=cache,
                grid_budget_bytes=resolved_grid_budget,
                max_nonlocal_pairs=max_nonlocal_pairs,
                operation=lambda operator: composite_rks_hvp(
                    operator,
                    vector,
                    cache=cache,
                    integral_budget_bytes=integral_budget_bytes,
                    solver_options=solver_options,
                ),
            )
        raise NotImplementedError(
            "public HVP requires a linked native CPU/CUDA owner or an admitted CPU composite model"
        )

    def hessian_vector_products(
        self,
        atoms: Iterable[Atom | tuple[str | int, Sequence[float]]],
        directions: typing.Any,
        *,
        charge: int = 0,
        multiplicity: int = 1,
        output_budget_bytes: int = 64 << 20,
        integral_budget_bytes: int = 64 << 20,
        grid_budget_bytes: int | None = None,
        solver_options: typing.Any = None,
        max_eri_primitives: int | None = None,
        max_map_terms: int | None = None,
        numeric_budget_bytes: int | None = None,
        response_budget_bytes: int | None = None,
    ) -> typing.Any:
        """Apply the linked CPU KS Hessian to several directions of one geometry.

        ``directions`` is a nonempty finite real array of shape
        ``(nrhs, natoms, 3)``. Return immutable direction and action arrays of
        that shape, in input order, with an aggregate native work receipt.
        Directions use Bohr and act on a Hessian in Hartree/Bohr squared.

        One accepted SCF state serves the complete panel. Width-limited groups
        of independent solves share native response actions when admitted;
        otherwise the same solves stream individually without building a
        Hessian. Output and work caps cover the whole panel. A ``ResourceBudget``
        is composed with the native panel floor before SCF. Failure publishes
        nothing. Unsupported methods, CUDA and older libraries do not select
        a Python numerical fallback. See :ref:`python-calculation-backends`,
        :ref:`python-calculation-values`, :ref:`python-calculation-errors` and
        :ref:`python-calculation-ownership`.
        """
        from ._native_cpu_hessian import run_native_cpu

        if not self._native_cpu_second_order or not all(
            hasattr(self._library, name)
            for name in (
                "generativeqc_ks_hvp_cpu_batch_v1",
                "generativeqc_ks_hvp_cpu_batch_minimum_bytes_v1",
            )
        ):
            raise NotImplementedError("HVP panels require a linked native CPU KS owner")
        native_atoms = self._checked_public_second_order_atoms(
            atoms, multiplicity=multiplicity, endpoint="hvp"
        )
        if directions is None:
            raise ValueError(
                "directions must be a nonempty finite real array with shape (nrhs, natoms, 3)"
            )
        return run_native_cpu(
            self,
            native_atoms,
            charge=charge,
            multiplicity=multiplicity,
            directions=directions,
            output_budget_bytes=output_budget_bytes,
            integral_budget_bytes=integral_budget_bytes,
            grid_budget_bytes=(
                (128 << 20) if grid_budget_bytes is None else grid_budget_bytes
            ),
            solver_options=solver_options,
            max_eri_primitives=max_eri_primitives,
            max_map_terms=max_map_terms,
            numeric_budget_bytes=numeric_budget_bytes,
            response_budget_bytes=response_budget_bytes,
        )

    def hessian(
        self,
        atoms: Cell | Iterable[Atom | tuple[str | int, Sequence[float]]],
        *,
        charge: int = _UNSET,
        multiplicity: int = _UNSET,
        block_size: int | None = None,
        cache: typing.Any = ".artifacts",
        strategy: str | None = None,
        output_budget_bytes: int = 64 << 20,
        integral_budget_bytes: int = 64 << 20,
        solver_options: typing.Any = None,
        grid_budget_bytes: int | None = None,
        max_nonlocal_pairs: int = 2_000_000_000,
        max_eri_primitives: int | None = None,
        max_map_terms: int | None = None,
        numeric_budget_bytes: int | None = None,
        response_budget_bytes: int | None = None,
        response_cache_precision: str = "fp64",
    ) -> typing.Any:
        """Assemble a bounded analytic molecular Hessian or periodic Gamma force constants.

        For finite molecular inputs, the returned matrix is raw analytic and
        never post-hoc symmetrized or projected. For periodic :class:`Cell`
        inputs, evaluates centered differences of native analytic periodic
        forces and returns a :class:`PeriodicForceConstants` record whose
        default ``matrix`` applies symmetrization and translational acoustic
        sum-rule projection (raw residuals are reported on
        ``raw_symmetry_error`` and ``raw_asr_residual``; use
        :meth:`periodic_force_constants` with ``symmetrize=False,
        project_acoustic_sum_rule=False`` for unprocessed periodic force
        constants). The output budget must hold both the dense matrix and
        immutable publication; integral/response resources retain their
        independently checked contracts.

        The CPU PBE0 RKS and B3LYP RKS/UKS paths require direct all-electron FP64;
        Cartesian/spherical AOs and full-range exchange in (0, 1] are admitted.
        Uncut two-body D3(BJ) is an additive source with no extra CPKS solve.
        Corrected output budgets must hold three dense matrices (the detached
        electronic matrix, private sum and immutable publication); simultaneous
        correction workspace uses ``dispersion_memory_budget_bytes``.
        Canonical B3LYP instead uses the linked native CPU aggregate owner and
        also admits scalar ECPs within the native operator and resource bounds.
        The default Hessian inventory also links canonical all-electron PBE0
        RKS/UKS, bare and named D3(BJ), and canonical bare Cartesian LDA/PBE RKS.
        The aggregate owner defaults to scalar response. Native LDA/PBE also
        accept recycled groups of two to four RHS when the library links that
        schedule. Linked native LDA/PBE can also stream explicit ``"sequential"``
        requests, with one independent solve at a time. The requested ``block_size``
        then describes a logical partition only. Block GMRES and wider recycle
        groups remain on the bounded compatibility path where supported. The native output
        reservation includes two matrix panels plus one direction and one native
        column; the common corrected-output gate remains conservative. Native
        CPU defaults use physical response rtol=1e-10 and atol=1e-12; an explicitly
        supplied solver retains its original gates, including atol=0.
        ``max_eri_primitives`` optionally replaces the native CPU default of
        100,000,000 first-plus-curvature nuclear ERI primitive visits across all
        requested columns. It bounds work, not bytes/time or induced-Fock work;
        other execution paths reject this control rather than ignoring it.
        ``max_map_terms`` overrides the separate native CPU contraction and
        assembly work cap (default ``2**40``), with all other limits unchanged.
        Other execution paths reject this control.
        For the linked native CPU owner, ``numeric_budget_bytes`` and
        ``response_budget_bytes`` bound aggregate derivative storage and its
        response subreservation (default ``response_budget_bytes`` is 128 MiB;
        when ``numeric_budget_bytes`` is omitted it auto-sizes to at least
        512 MiB and enough to cover the active sub-budgets). Inspect
        ``capabilities.second_order_backend`` and
        ``capabilities.second_order_options`` to discover which execution route
        and keyword arguments are accepted without probing private attributes.
        Additional space can admit reusable coordinate sources without changing
        work limits.

        The native CUDA endpoint uses compiler automatic differentiation and implicit CPKS, not
        displaced SCFs. Its RKS/UKS owner assembles scalar columns
        (``block_size=None`` or ``1``). The default is ``"scalar"`` when
        using a native owner and ``"recycled"`` for the LDA/PBE compatibility
        owner. CUDA rejects explicit recycling and block solves.
        CUDA returns an aggregate native result: intermediate/source-component
        panels remain on device rather than being exported for Python assembly.
        ``grid_budget_bytes`` bounds its numeric AO/grid/pair workspace;
        ``max_nonlocal_pairs`` independently caps ordered nonlocal pairs per action.
        CUDA's optional ``response_cache_precision="fp32-proposal"`` compresses
        the repeated-column CPKS operator; FP64 physical CPKS still gates the result.
        Tight SCF/response tolerances and a converged grid remain necessary.

        Return a detached result record with a ``matrix`` of shape
        ``(3*natoms, 3*natoms)`` in Hartree/Bohr squared. The qualified context
        and failure/lifetime rules are those of :ref:`python-calculation-backends`,
        :ref:`python-calculation-errors` and :ref:`python-calculation-ownership`."""
        from .periodic import Cell as PeriodicCellType

        if isinstance(atoms, PeriodicCellType):
            if (
                block_size is not None
                or strategy is not None
                or max_eri_primitives is not None
                or max_map_terms is not None
                or numeric_budget_bytes is not None
                or response_budget_bytes is not None
                or grid_budget_bytes is not None
                or solver_options is not None
                or response_cache_precision != "fp64"
                or integral_budget_bytes != (64 << 20)
                or max_nonlocal_pairs != 2_000_000_000
            ):
                raise NotImplementedError(
                    "molecular derivative resource/solver controls are not supported "
                    "for periodic Cell Hessian evaluation"
                )
            self._validate_periodic_request(
                atoms,
                charge=charge,
                multiplicity=multiplicity,
                requested_properties=frozenset({"energy", "forces"}),
                operation="hessian",
            )
            if (
                type(output_budget_bytes) is not int
                or not 0 < output_budget_bytes < 2**63
            ):
                raise ValueError(
                    "output_budget_bytes must be a positive int64 byte count"
                )
            coordinates = 3 * len(atoms.atoms)
            output_peak_bound = (
                2 * coordinates * coordinates * np.dtype(np.float64).itemsize
            )
            if output_peak_bound > output_budget_bytes:
                raise ValueError(
                    "full periodic Hessian output and immutable publication exceed "
                    "output_budget_bytes"
                )
            from .phonons import compute_periodic_force_constants

            return compute_periodic_force_constants(self, atoms, supercell=(1, 1, 1))

        if charge is _UNSET:
            charge = 0
        if multiplicity is _UNSET:
            multiplicity = 1

        native_atoms = self._checked_public_second_order_atoms(
            atoms, multiplicity=multiplicity, endpoint="hessian"
        )
        if self._compiled_user_xc is not None and (
            strategy not in (None, "scalar") or block_size not in (None, 1)
        ):
            raise NotImplementedError("user XC Hessian uses native scalar columns")
        coordinates = 3 * len(native_atoms)
        sequential_width = None
        if (
            self._native_cpu_second_order
            and not self._native_cpu_scalar_only_second_order
            and strategy == "sequential"
            and hasattr(self._library, "generativeqc_ks_hessian_cpu_sequential_v1")
        ):
            sequential_width = min(4, coordinates) if block_size is None else block_size
            if (
                type(sequential_width) is not int
                or not 1 <= sequential_width <= coordinates
            ):
                raise ValueError("block_size must be between 1 and 3*natoms")
        recycle_width = None
        if (
            self._native_cpu_second_order
            and not self._native_cpu_scalar_only_second_order
            and (
                strategy == "recycled" or (strategy is None and block_size is not None)
            )
            and hasattr(self._library, "generativeqc_ks_hessian_cpu_recycled_v1")
        ):
            width = min(4, coordinates) if block_size is None else block_size
            if type(width) is int and 2 <= width <= min(4, coordinates):
                recycle_width = width
        use_native_cpu = self._native_cpu_second_order and (
            self._native_cpu_scalar_only_second_order
            or (block_size in (None, 1) and strategy in (None, "scalar"))
            or recycle_width is not None
            or sequential_width is not None
        )
        if self._native_cpu_second_order and not use_native_cpu:
            raise NotImplementedError(
                "CPU LDA/PBE Hessian requires native scalar or recycled "
                "groups of two through four, or a linked native sequential schedule"
            )
        if max_eri_primitives is not None and not use_native_cpu:
            raise NotImplementedError(
                "max_eri_primitives requires the linked native CPU Hessian owner"
            )
        if max_map_terms is not None and not use_native_cpu:
            raise NotImplementedError(
                "max_map_terms requires the linked native CPU Hessian owner"
            )
        if (
            numeric_budget_bytes is not None or response_budget_bytes is not None
        ) and not use_native_cpu:
            raise NotImplementedError(
                "numeric_budget_bytes and response_budget_bytes require the linked native CPU Hessian owner"
            )
        if response_cache_precision not in ("fp64", "fp32-proposal"):
            raise ValueError(
                "response_cache_precision must be 'fp64' or 'fp32-proposal'"
            )
        if response_cache_precision != "fp64" and not self._cuda_rks_second_order:
            raise NotImplementedError("fp32-proposal response cache requires CUDA")
        if type(output_budget_bytes) is not int or not 0 < output_budget_bytes < 2**63:
            raise ValueError("output_budget_bytes must be a positive int64 byte count")
        output_peak_bound = (
            (3 if self._d3_second_order_spec is not None else 2)
            * coordinates
            * coordinates
            * np.dtype(np.float64).itemsize
        )
        if output_peak_bound > output_budget_bytes:
            raise ValueError(
                "full RKS Hessian output and immutable publication exceed "
                "output_budget_bytes"
            )
        if use_native_cpu:
            from ._native_cpu_hessian import run_native_cpu

            if (
                recycle_width is None
                and sequential_width is None
                and block_size is not None
                and (type(block_size) is not int or block_size != 1)
            ):
                raise ValueError("native CPU Hessian requires block_size=None or 1")
            if (
                recycle_width is None
                and sequential_width is None
                and strategy not in (None, "scalar")
            ):
                raise NotImplementedError(
                    "native CPU Hessian supports only strategy='scalar'"
                )
            return run_native_cpu(
                self,
                native_atoms,
                charge=charge,
                multiplicity=multiplicity,
                integral_budget_bytes=integral_budget_bytes,
                grid_budget_bytes=(
                    (128 << 20) if grid_budget_bytes is None else grid_budget_bytes
                ),
                output_budget_bytes=output_budget_bytes,
                solver_options=solver_options,
                max_eri_primitives=max_eri_primitives,
                max_map_terms=max_map_terms,
                numeric_budget_bytes=numeric_budget_bytes,
                response_budget_bytes=response_budget_bytes,
                recycle_block_size=recycle_width,
                sequential_block_size=sequential_width,
            )
        if self._cuda_rks_second_order:
            from ._native_hessian import run_native_cuda

            if block_size is not None and (
                type(block_size) is not int or block_size != 1
            ):
                raise ValueError("native CUDA Hessian requires block_size=None or 1")
            if strategy not in (None, "scalar"):
                raise NotImplementedError(
                    "native CUDA Hessian supports only strategy='scalar'; no Krylov recycling"
                )
            return run_native_cuda(
                self,
                native_atoms,
                charge=charge,
                multiplicity=multiplicity,
                integral_budget_bytes=integral_budget_bytes,
                output_budget_bytes=output_budget_bytes,
                grid_budget_bytes=(
                    (1 << 30) if grid_budget_bytes is None else grid_budget_bytes
                ),
                max_nonlocal_pairs=max_nonlocal_pairs,
                solver_options=solver_options,
                response_cache_precision=response_cache_precision,
            )
        if self._composite_rks_second_order:
            from .composite_rks_hessian import composite_rks_hessian

            if block_size is not None and (
                type(block_size) is not int or block_size != 1
            ):
                raise ValueError(
                    "composite Hessian currently requires block_size=None or 1"
                )
            if strategy not in (None, "recycled"):
                raise ValueError(
                    "composite Hessian currently uses the default scalar response strategy"
                )
            return self._run_public_rks_second_order(
                native_atoms,
                charge=charge,
                multiplicity=multiplicity,
                cache=cache,
                output_budget_bytes=output_budget_bytes,
                grid_budget_bytes=(
                    (2 << 30) if grid_budget_bytes is None else grid_budget_bytes
                ),
                max_nonlocal_pairs=max_nonlocal_pairs,
                operation=lambda operator: composite_rks_hessian(
                    operator,
                    cache=cache,
                    integral_budget_bytes=integral_budget_bytes,
                    output_budget_bytes=output_budget_bytes,
                    solver_options=solver_options,
                ),
            )
        raise NotImplementedError(
            "public Hessian requires a linked native CPU/CUDA owner or an admitted CPU composite model"
        )

    def stable_singlepoint(
        self,
        atoms: Iterable[Atom | tuple[str | int, Sequence[float]]],
        *,
        charge: int = 0,
        multiplicity: int = 1,
        properties: Iterable[str] | None = None,
        policy: SpinRootPolicy | None = None,
        previous: SpinRootResult | None = None,
    ) -> SpinRootResult:
        """Require a stable real-internal UHF/UKS root before publishing E/forces.

        This explicit CPU/CUDA FP64 all-electron workflow certifies unscreened
        Direct exact J/K with SCF screening at most 1e-12. It reuses native
        SCF, J/K, SCF-domain XC and the shared coupled response action.
        ``SpinRootPolicy`` bounds the full spectrum/restarts and failure gates.
        ``previous`` is a completed ``SpinRootResult`` for the same model; its
        occupied spaces are projected as a seed and the new root is independently
        requalified. Root switches reject unless the policy explicitly allows
        them. Stable states pass through; unstable states need a lower, stationary,
        fully stable restart. Failure publishes no energy or force result.

        Coordinates are Bohr, energies Hartree and analytic forces Hartree/Bohr.
        UHF, native UMP2 (qualifying the UHF reference determinant), polarized
        LDA/PBE, ``pbe0-uks`` and ``b3lyp-uks`` are admitted on both CPU and
        CUDA; density fitting, COSX, ECP, mixed precision, complex/spin-flip
        stability, range-separated/meta-GGA/VV10 functionals and unqualified XC
        fail closed. Install ``generativeqc[stability]`` for the bounded linear
        algebra. This is not a global-minimum or arbitrary spatial-symmetry proof.
        """
        from ._spin_root_workflow import stable_singlepoint
        from .periodic import _reject_unadmitted_periodic_system

        _reject_unadmitted_periodic_system(
            atoms,
            method_name=self._method_name,
            capabilities=self._capabilities,
            operation="stable_singlepoint",
        )
        owner = self._singlepoint_context
        with owner.lock if owner is not None else nullcontext():
            return stable_singlepoint(
                self,
                atoms,
                charge=charge,
                multiplicity=multiplicity,
                properties=properties,
                policy=policy,
                previous=previous,
            )

    def check_stability(
        self,
        atoms: Iterable[Atom | tuple[str | int, Sequence[float]]],
        *,
        charge: int = 0,
        multiplicity: int = 1,
        internal: bool = True,
        external: bool = False,
        options: StabilityCheckOptions | None = None,
    ) -> StabilityReport:
        """Run an optional full Davidson orbital-Hessian stability check on a converged SCF state.

        Alongside the default lightweight closed-shell HOMO->LUMO frontier probe,
        this opt-in workflow calls the native C++ preconditioned block-Davidson
        stability solver (``src/solver/orbital_stability.cpp``) to test:

        - ``internal=True``: real internal stability (``RKS->RKS``, ``RHF->RHF``,
          ``UKS->UKS``, ``UHF->UHF``);
        - ``external=True``: closed-shell real external spin-symmetry-breaking
          stability (``RKS->UKS``, ``RHF->UHF``), useful for bond breaking,
          diradicals, and transition states.

        When ``options`` is provided, it supersedes the ``internal`` / ``external``
        shorthand booleans.
        """
        from .orbital_stability import StabilityCheckOptions
        from .periodic import _reject_unadmitted_periodic_system

        _reject_unadmitted_periodic_system(
            atoms,
            method_name=self._method_name,
            capabilities=self._capabilities,
            operation="check_stability",
        )

        resolved = (
            StabilityCheckOptions(internal=internal, external=external)
            if options is None
            else options
        )
        if not isinstance(resolved, StabilityCheckOptions):
            raise TypeError("options must be a StabilityCheckOptions instance or None")
        result = self.singlepoint(
            atoms,
            charge=charge,
            multiplicity=multiplicity,
            properties=("energy",),
            stability_check=resolved,
        )
        assert result.stability is not None
        return result.stability

    def singlepoint(
        self,
        atoms: Cell | Iterable[Atom | tuple[str | int, Sequence[float]]],
        *,
        charge: int = _UNSET,
        multiplicity: int = _UNSET,
        properties: Iterable[str] | None = None,
        stability_check: bool | str | StabilityCheckOptions | None = _UNSET,
        kpoints: KPointSampling | None = None,
        occupations: OccupationMetadata | None = None,
    ) -> Result:
        """Compute energy, optional analytic forces and mean-field electronic properties.

        All-electron HF/KS accepts opt-in ``dipole`` (xyz e*Bohr about the
        coordinate origin), ``charges`` (Mulliken and Lowdin, in electron-charge
        units), and ``density`` (detached total/spin AO matrices, point
        sampling and Cube export). These FP64 analyses and sampling follow
        the selected CPU/CUDA backend; no second SCF is performed. They
        are not yet admitted with resource budgets, ECPs, correlated methods
        or xTB. Density sampling supports basis functions through f.

        Energy and convergence diagnostics are always returned. Select
        ``properties=("energy",)`` to omit analytic-force evaluation; the
        returned ``Result.forces`` is then ``None``. RCCSD retains its energy-only
        default, as do direct all-electron CPU LDA/PBE calculations; request
        ``properties=("energy", "forces")`` explicitly for their bounded force
        domains. Other methods request their supported properties,
        except density-fitted MP2, which also defaults to energy only.

        GFN2 retains one native runtime per calculator while starting fresh SCC
        for every call, including changed geometries. Use ``clear_cache()`` to
        release its resident storage; later calls rebuild it automatically.

        Coordinates are finite ``(natoms, 3)`` Bohr values in atom order.
        The scalar energy is Hartree; forces are ``(natoms, 3)`` Hartree/Bohr.
        Invalid inputs raise TypeError/ValueError; unsupported combinations,
        native failures or nonconvergence raise without publishing a partial
        Result. Resource-aware failures can carry allocation diagnostics.
        Returned force storage outlives the synchronous call.
        See :ref:`python-calculation-errors` and :ref:`python-calculation-ownership`."""
        from .orbital_stability import normalize_stability_check

        resolved_stability = (
            getattr(self, "_stability_check", None)
            if stability_check is _UNSET
            else normalize_stability_check(stability_check)
        )
        owner = self._singlepoint_context
        with owner.lock if owner is not None else nullcontext():
            return self._singlepoint(
                atoms,
                charge=charge,
                multiplicity=multiplicity,
                properties=properties,
                stability_check=resolved_stability,
                kpoints=kpoints,
                occupations=occupations,
            )

    def converge_periodic_state(
        self,
        cell: Cell,
        *,
        kpoints: KPointSampling | None = None,
        occupations: OccupationMetadata | None = None,
        properties: Iterable[str] | None = ("energy",),
    ) -> typing.Any:
        """Converge a periodic DFT SCF state and return a reusable :class:`PeriodicState`.

        The returned :class:`PeriodicState` retains the converged native SCF
        state so :meth:`PeriodicState.band_structure` and
        :meth:`PeriodicState.density_of_states` can be evaluated repeatedly on
        arbitrary Brillouin-zone paths or denser meshes without re-running SCF
        or mutating the converged state.

        Raises ``TypeError`` if ``cell`` is not a ``Cell``,
        ``NotImplementedError`` for methods that do not support periodic band
        structures, and ``RuntimeError`` if SCF fails to converge.
        """
        from .periodic import Cell as PeriodicCellType
        from .periodic import PeriodicState

        if not isinstance(cell, PeriodicCellType):
            raise TypeError("converge_periodic_state requires a Cell instance")
        if not (
            self._capabilities.periodic.supported
            and self._method != _native.METHOD_GFN2_XTB
        ):
            raise NotImplementedError(
                f"converge_periodic_state is currently admitted only for periodic "
                f"Gaussian DFT methods, not {self._method_name!r}"
            )
        retained: list[typing.Any] = []
        owner = self._singlepoint_context
        with owner.lock if owner is not None else nullcontext():
            result = self._singlepoint(
                cell,
                properties=properties,
                kpoints=kpoints,
                occupations=occupations,
                _retain_periodic_state=retained,
            )
        if not result.converged or not retained:
            raise RuntimeError(
                "periodic SCF did not converge; no reusable PeriodicState was published"
            )
        library, context, calculation = retained[0]
        try:
            assert result.periodic is not None
            ks_payload = (
                self._ks_options.to_payload() if self._ks_options is not None else None
            )
            aux = self._auxiliary_basis
            df_payload: dict[str, object] = {
                "density_fitting_mode": int(self._density_fitting_mode),
                "density_fitting_relative_threshold": float(
                    self._density_fitting_relative_threshold
                ),
                "auxiliary_basis": (
                    aux.identity
                    if hasattr(aux, "identity")
                    else (None if aux is None else str(aux))
                ),
                "basis_representation": self._representation_name,
            }
            basis_name = (
                self._basis if isinstance(self._basis, str) else str(self._basis)
            )
            basis_obj = self._basis
            if isinstance(basis_obj, str):
                from .resources_hf import _resource_basis_snapshot

                try:
                    basis_obj = _resource_basis_snapshot(
                        basis_obj, self._representation_name, self._library
                    )
                except (
                    FileNotFoundError,
                    KeyError,
                    LookupError,
                    TypeError,
                    ValueError,
                ):
                    basis_obj = None
            by_element = getattr(basis_obj, "by_element", None)
            ecp_core_total = sum(
                int(getattr(by_element[atom.atomic_number], "ecp_core_electrons", 0))
                if by_element is not None and atom.atomic_number in by_element
                else 0
                for atom in cell.atoms
            )
            resolved_kpoints = result.periodic.kpoints
            resolved_occupations = result.periodic.occupations
        except BaseException:
            if calculation.value:
                library.generativeqc_calculation_destroy(calculation)
            if context.value:
                library.generativeqc_context_destroy(context)
            raise
        # Ownership of (context, calculation) transfers unconditionally into
        # PeriodicState.__init__, which guarantees single-owner cleanup via
        # close() if initialization fails (preventing double destruction).
        return PeriodicState(
            library=library,
            context=context,
            calculation=calculation,
            result=result,
            cell=cell,
            method=self._method_name,
            basis=basis_name,
            kpoints=resolved_kpoints,
            occupations=resolved_occupations,
            ks_payload=ks_payload,
            density_fitting_payload=df_payload,
            spin_polarized=(
                (
                    self._ks_options is not None
                    and self._ks_options.method_ir.spin == "polarized"
                )
                or self._method
                in (
                    _native.METHOD_LDA_UKS,
                    _native.METHOD_PBE_UKS,
                    _native.METHOD_R2SCAN_UKS,
                )
                or self._method_name.endswith(("-uks", ":uks"))
            ),
            ecp_core_electrons=ecp_core_total,
        )

    def periodic_force_constants(
        self,
        cell: Cell,
        *,
        supercell: Sequence[int] = (1, 1, 1),
        kpoints: KPointSampling | None = None,
        occupations: OccupationMetadata | None = None,
        masses_dalton: Sequence[float] | None = None,
        step_bohr: float = 5.0e-4,
        symmetrize: bool = True,
        project_acoustic_sum_rule: bool = True,
    ) -> typing.Any:
        """Assemble harmonic supercell force constants for a periodic ``Cell``.

        Uses crystal lattice translational invariance across ``supercell`` so only
        the primitive-cell atoms are displaced (``6 * n_prim`` analytic force
        evaluations), supporting both CPU and CUDA for all admitted periodic
        methods with analytic forces (including ``gfn2-xtb``, semilocal/meta-GGA
        RKS/UKS, global and screened hybrids, ECPs, and D3/D4 dispersion).
        """
        from .periodic import Cell as PeriodicCellType
        from .periodic import _reject_unadmitted_periodic_system
        from .phonons import compute_periodic_force_constants

        if not isinstance(cell, PeriodicCellType):
            raise TypeError("periodic_force_constants requires a Cell instance")
        _reject_unadmitted_periodic_system(
            cell,
            method_name=self._method_name,
            capabilities=self._capabilities,
            operation="hessian",
        )
        periodic_caps = self._capabilities.periodic
        if (
            self._device_name not in periodic_caps.supported_backends
            or "forces" not in periodic_caps.supported_properties
        ):
            raise NotImplementedError(
                f"periodic force constants require analytic periodic forces for "
                f"{self._method_name!r} on backend {self._device_name!r}"
            )
        return compute_periodic_force_constants(
            self,
            cell,
            supercell=supercell,
            kpoints=kpoints,
            occupations=occupations,
            masses_dalton=masses_dalton,
            step_bohr=step_bohr,
            symmetrize=symmetrize,
            project_acoustic_sum_rule=project_acoustic_sum_rule,
        )

    def periodic_phonons(
        self,
        cell: Cell,
        *,
        supercell: Sequence[int] = (1, 1, 1),
        qpoints: KPointSampling | Sequence[Sequence[float]] | None = None,
        kpoints: KPointSampling | None = None,
        occupations: OccupationMetadata | None = None,
        masses_dalton: Sequence[float] | None = None,
        step_bohr: float = 5.0e-4,
        project_acoustic_sum_rule: bool = True,
        labels: Sequence[tuple[int, str]] | None = None,
    ) -> typing.Any:
        """Compute harmonic phonon frequencies and polarization modes across ``qpoints``.

        Assembles supercell force constants via :meth:`periodic_force_constants`
        and diagonalizes the Wigner-Seitz minimum-image dynamical matrix ``D(q)``
        at each requested fractional phonon wavevector (defaulting to Gamma when
        ``qpoints`` is ``None``).
        """
        from .periodic import KPointSampling as KPointSamplingType

        fc = self.periodic_force_constants(
            cell,
            supercell=supercell,
            kpoints=kpoints,
            occupations=occupations,
            masses_dalton=masses_dalton,
            step_bohr=step_bohr,
            project_acoustic_sum_rule=project_acoustic_sum_rule,
        )
        resolved_q = KPointSamplingType.gamma() if qpoints is None else qpoints
        return fc.phonon_dispersion(resolved_q, labels=labels)

    def periodic_cpks_hvp(
        self,
        cell: Cell,
        direction: Sequence[Sequence[float]] | np.ndarray,
        *,
        kpoints: KPointSampling | None = None,
        occupations: OccupationMetadata | None = None,
        tolerance: float = 1.0e-9,
        max_iterations: int = 64,
    ) -> typing.Any:
        """Compute an analytic periodic CPKS atomic Hessian-vector product ``H @ v``.

        Converges a primitive-cell periodic SCF state once via
        :meth:`converge_periodic_state` and solves the matrix-free Sternheimer
        linear-response equations without re-solving SCF on displaced geometries.
        """
        with self.converge_periodic_state(
            cell, kpoints=kpoints, occupations=occupations
        ) as state:
            return state.cpks_hvp(
                direction, tolerance=tolerance, max_iterations=max_iterations
            )

    def periodic_dfpt_dynamical_matrix(
        self,
        cell: Cell,
        q_fractional: Sequence[float],
        *,
        kpoints: KPointSampling | None = None,
        occupations: OccupationMetadata | None = None,
        tolerance: float = 1.0e-9,
        max_iterations: int = 64,
        masses_dalton: Sequence[float] | None = None,
    ) -> typing.Any:
        """Compute primitive-cell DFPT force constants and dynamical matrix ``D(q)``.

        Converges a primitive-cell periodic SCF state once via
        :meth:`converge_periodic_state` and evaluates :meth:`PeriodicState.dfpt_qpoint`
        at the arbitrary fractional phonon wavevector ``q_fractional`` without
        supercell expansion.
        """
        with self.converge_periodic_state(
            cell, kpoints=kpoints, occupations=occupations
        ) as state:
            return state.dfpt_qpoint(
                q_fractional,
                tolerance=tolerance,
                max_iterations=max_iterations,
                masses_dalton=masses_dalton,
            )

    def periodic_dfpt_phonons(
        self,
        cell: Cell,
        qpoints: KPointSampling | Sequence[Sequence[float]] | None = None,
        *,
        kpoints: KPointSampling | None = None,
        occupations: OccupationMetadata | None = None,
        tolerance: float = 1.0e-9,
        max_iterations: int = 64,
        masses_dalton: Sequence[float] | None = None,
        labels: Sequence[tuple[int, str]] | None = None,
    ) -> typing.Any:
        """Compute primitive-cell DFPT phonon dispersion across arbitrary ``qpoints``.

        Converges a primitive-cell periodic SCF state once via
        :meth:`converge_periodic_state` and evaluates :meth:`PeriodicState.dfpt_phonons`
        at each requested fractional wavevector (defaulting to Gamma when
        ``qpoints`` is ``None``) without supercell expansion.
        """
        from .periodic import KPointSampling as KPointSamplingType

        resolved_q = KPointSamplingType.gamma() if qpoints is None else qpoints
        with self.converge_periodic_state(
            cell, kpoints=kpoints, occupations=occupations
        ) as state:
            return state.dfpt_phonons(
                resolved_q,
                tolerance=tolerance,
                max_iterations=max_iterations,
                masses_dalton=masses_dalton,
                labels=labels,
            )

    def singlepoint_components(
        self,
        atoms: Iterable[Atom | tuple[str | int, Sequence[float]]],
        *,
        companions: Iterable[str] | None = None,
        charge: int = 0,
        multiplicity: int = 1,
        properties: Iterable[str] | None = None,
    ) -> dict[str, Result]:
        """Execute an MP2/CCSD(T) group with one native HF reference.

        MP2 can supply ``rhf``; CCSD(T) can supply ``rhf`` and ``mp2``.
        UMP2 can supply ``uhf``; UCCSD(T) can supply ``uhf`` and ``ump2``.
        Omitting ``companions`` requests the matching HF reference.
        Unrestricted groups support analytic forces and explicit fitted operators
        on CPU/CUDA; companions never substitute a restricted reference.
        Coordinates and outputs have the same units as :meth:`singlepoint`.
        All requested analytic forces must complete before any group is returned.
        Method-specific response solves remain separate, while the reference,
        selected integral source and compatible restricted correction-basis OVOV
        block are shared. Unrestricted phases own bounded spin-aware transforms.
        """
        from .periodic import _reject_unadmitted_periodic_system

        _reject_unadmitted_periodic_system(
            atoms,
            method_name=self._method_name,
            capabilities=self._capabilities,
            operation="singlepoint_components",
        )
        if getattr(self, "_provider_initialization_intent", None) is not None:
            raise NotImplementedError(
                "provider initialization intent does not admit companion execution"
            )
        unrestricted = self._method_name in ("ump2", "uccsd(t)")
        hf_method = "uhf" if unrestricted else "rhf"
        mp2_method = "ump2" if unrestricted else "mp2"
        names = (hf_method,) if companions is None else tuple(companions)
        allowed = (
            {hf_method}
            if self._method_name in ("mp2", "ump2")
            else {hf_method, mp2_method}
        )
        if self._method_name not in (
            "mp2",
            "ccsd(t)",
            "df-rccsd(t)",
            "df-ccsd(t)",
            "ump2",
            "uccsd(t)",
        ):
            raise NotImplementedError("companions require MP2 or CCSD(T)")
        if not names or len(set(names)) != len(names) or not set(names) <= allowed:
            raise ValueError("unsupported or duplicate companion methods")
        if not hasattr(self._library, "generativeqc_calculation_execute_components_v1"):
            raise RuntimeError(
                "native library lacks same-reference component execution"
            )
        outputs: dict[str, Result] = {}
        owner = self._singlepoint_context
        with owner.lock if owner is not None else nullcontext():
            result = self._singlepoint(
                atoms,
                charge=charge,
                multiplicity=multiplicity,
                properties=properties,
                component_methods=names,
                component_outputs=outputs,
            )
        return {self._method_name: result, **outputs}

    def clear_cache(self) -> None:
        """Release retained singlepoint workspaces after in-flight calls finish.

        The calculator remains usable. This is also done when the calculator is
        collected. Prepared batches returned separately retain their own owners.
        """
        if self._singlepoint_context is not None:
            self._singlepoint_context.clear()
