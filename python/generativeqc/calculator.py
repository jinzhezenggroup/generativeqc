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
    CorrelationResult,  # noqa: F401 - legacy public import path
    MethodCapabilities,
    Primitive,
    Result,
    Shell,
)
from ._method_native import capabilities as _native_method_capabilities
from ._model_resolution import (
    ModelResolutionInput,
    resolve_model_identity,
)
from ._model_resolution import (
    snapshot_basis as _snapshot_basis,
)
from ._result_translation import (
    read_cc_performance_result as _read_cc_performance_result,
)
from ._result_translation import read_correlation_result as _read_correlation_result
from .accuracy import AccuracyAssessment, ResolvedModel, TargetAccuracy
from .basis import BasisSet
from .basis_capabilities import (
    basis_capability,
    require_basis,
    resolved_basis_metadata,
)
from .elements import checked_integer
from .initial_guess import InitialGuessSpec, read_initial_guess_diagnostic
from .profiles import canonical_hash

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence
    from pathlib import Path

    from .host_resources import HostResources
    from .spin_roots import SpinRootPolicy, SpinRootResult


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


class Calculator:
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
        if target_accuracy is not None and not isinstance(
            target_accuracy, TargetAccuracy
        ):
            raise TypeError("target_accuracy must be a TargetAccuracy contract")
        self._target_accuracy = target_accuracy
        if resource_budget is not None:
            from generativeqc_compiler.common.resources import ResourceBudget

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
        requested_ks_options = ks_options
        self._dispersion_method_ir = None
        if device not in {"cpu", "cuda"}:
            raise ValueError("device must be 'cpu' or 'cuda'")

        automatic_libxc_resolution = None
        automatic_libxc_public_name = None
        automatic_libxc_transport = None
        discovered_native_graph = None
        named_model = None
        selected_library = _selected_library
        canonical_method = None
        native_method_id = None

        from generativeqc_compiler.method import (
            D3Spec,
            D4Spec,
            DispersionCorrectionPrimitive,
            GeometricCounterpoisePrimitive,
            MethodIR,
            resolve_method,
            validate_basis_snapshot,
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
            explicit_cpu_df = (
                device == "cpu"
                and str(density_fitting).lower() == "cpu"
                and auxiliary_basis is not None
            )
            if (
                str(precision).lower() != "fp64"
                or not (direct or explicit_cpu_df)
                or initial_guess not in (None, "auto")
                or resource_budget is not None
                or cpu_packed_eri_maximum_bytes
            ):
                raise NotImplementedError(
                    "compiled user XC requires Direct FP64 or explicit CPU FP64 DF-J "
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
                    role = named_model.correction_role if named_model else None
                    if role is CorrectionRole.DETACHED:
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
        representations = {
            "cartesian": _native.BASIS_CARTESIAN,
            "spherical": _native.BASIS_SPHERICAL,
        }
        intrinsic_xtb_basis = method_id == _native.METHOD_GFN2_XTB
        resolve_orbital_name = resolve_auxiliary_name = False
        if intrinsic_xtb_basis:
            if basis is not None:
                raise ValueError(
                    "GFN2-xTB uses its intrinsic minimal basis; omit the basis argument"
                )
            if basis_representation not in (None, "cartesian"):
                raise ValueError(
                    "GFN2-xTB does not accept a Gaussian basis representation"
                )
            if auxiliary_basis is not None:
                raise ValueError("GFN2-xTB does not accept an auxiliary Gaussian basis")
            basis_representation = "cartesian"
        else:
            if basis is None:
                if (
                    supplied_method_ir is not None
                    and supplied_method_ir.basis is not None
                ):
                    if supplied_method_ir.identifier != "R2SCAN-3c":
                        raise NotImplementedError(
                            "automatic composite basis loading is qualified only for canonical r2SCAN-3c"
                        )
                    from .r2scan3c import load_r2scan3c_basis

                    if selected_library is None:
                        selected_library = _native.load_library(
                            device=device, device_id=int(device_id)
                        )
                    basis = load_r2scan3c_basis(library=selected_library)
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
            "cpu_reference": _native.DENSITY_FITTING_CPU_REFERENCE,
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
            if device != "cuda" and not unrestricted_correlated:
                raise NotImplementedError("full DF correlated methods require CUDA")
            if auxiliary_basis is None:
                raise ValueError(
                    "full DF requires an explicit shared JK/correlation auxiliary basis"
                )
        if density_fitting_mode == _native.DENSITY_FITTING_CORRELATION_CUDA:
            if method_id != _native.METHOD_MP2 and not unrestricted_correlated:
                raise ValueError(
                    "correlation_cuda density fitting is an MP2 reference contract"
                )
            if device != "cuda" and not unrestricted_correlated:
                raise NotImplementedError("correlation-only DF-MP2 requires CUDA")
            if auxiliary_basis is None:
                raise ValueError(
                    "correlation-only DF-MP2 requires an explicit auxiliary basis"
                )
        if intrinsic_df_rccsdt:
            required_modes = (
                (_native.DENSITY_FITTING_CUDA, _native.DENSITY_FITTING_FULL_CUDA)
                if device == "cuda"
                else (_native.DENSITY_FITTING_CPU_REFERENCE,)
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
        if not (0.0 < float(density_fitting_relative_threshold) < 1.0):
            raise ValueError(
                "density_fitting_relative_threshold must lie between zero and one"
            )
        if int(density_fitting_memory_budget_bytes) < 0:
            raise ValueError("density_fitting_memory_budget_bytes must be non-negative")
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
                cuda_r2scan3c_resource_graph,
            )

            def composite_resource_graph() -> bool:
                """Authenticate the backend-specific native composite owner."""
                nonlocal selected_library
                graph = self._dispersion_method_ir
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
        if self._method == _native.METHOD_GFN2_XTB:
            # Backend-specific admission is owned by native calculation preparation.
            # Native SDK builds may include GFN2 CUDA while CUDA wheels currently do not.
            if density_fitting_mode != _native.DENSITY_FITTING_NONE:
                raise ValueError("GFN2-xTB does not use Gaussian density fitting")
            if target_accuracy is not None:
                raise NotImplementedError(
                    "target_accuracy is not implemented for GFN2-xTB yet"
                )
            if resource_budget is not None:
                raise NotImplementedError(
                    "resource_budget planning is not implemented for GFN2-xTB yet"
                )
            for name, value in (
                ("max_iterations", max_iterations),
                ("diis_history", diis_history),
            ):
                if type(value) is not int or not 1 <= value <= 2**31 - 1:
                    raise ValueError(f"{name} must be a positive int32 for GFN2-xTB")
            if diis_history > 64:
                raise ValueError("GFN2-xTB mixer history must not exceed 64")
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
            if type(ccsd_frozen_core) is not int or ccsd_frozen_core < 0:
                raise ValueError("ccsd_frozen_core must be a non-negative integer")
            if ccsd_frozen_core:
                raise NotImplementedError(
                    "native coupled-cluster frozen-core references are not implemented"
                )
        if self._method == _native.METHOD_UMP2:
            if type(ccsd_frozen_core) is not int or ccsd_frozen_core < 0:
                raise ValueError("ccsd_frozen_core must be a non-negative integer")
            if ccsd_frozen_core:
                raise NotImplementedError(
                    "UMP2 frozen-core references are not implemented"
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
        self._ccsd_frozen_core = int(ccsd_frozen_core)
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
        self._library = (
            selected_library
            if selected_library is not None
            else _native.load_library(device=device, device_id=self._device_id)
        )
        if resolve_orbital_name or resolve_auxiliary_name:
            from ._basis_builtin import resolve_record

            if resolve_orbital_name:
                basis = resolve_record(self._library, basis, basis_representation)
            if resolve_auxiliary_name:
                auxiliary_basis = resolve_record(
                    self._library, auxiliary_basis, basis_representation
                )
        self._basis = basis
        self._auxiliary_basis = auxiliary_basis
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
            if self._method == _native.METHOD_GFN2_XTB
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
                except BaseException:
                    self.__dict__.clear()
                    self.__dict__.update(previous)
                    raise

            _execution_selector(self, configure_execution)

    def _initialize_execution(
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
    ) -> None:
        """Admit arithmetic, capabilities and guesses without resolving a new model.

        Ordinary calculators and application profiles use the same validation.
        This construction-only phase allocates no molecular workspace; failed
        optional arithmetic can therefore retry the immutable resolved model.
        """
        from generativeqc_compiler.method import (
            D4Spec,
            DispersionCorrectionPrimitive,
            resolve_method,
        )

        if self._application_precision_budget is not None:
            from .force_aware_numerics import TargetErrorBudget

            if not isinstance(self._application_precision_budget, TargetErrorBudget):
                raise TypeError(
                    "application precision requires an immutable TargetErrorBudget"
                )
            if device != "cuda" or self._method not in (
                _HF_METHODS | _method_manifest.NATIVE_DFT_METHOD_IDS
            ):
                raise NotImplementedError("application precision requires CUDA HF/KS")
        if (
            self._method == _native.METHOD_PBE_D4_RKS
            and self._precision_mode != _native.PRECISION_FP64
        ):
            raise NotImplementedError("PBE-D4 currently requires strict FP64")
        self._ks_options_version = 0
        if self._application_precision_budget is not None:
            query = getattr(
                self._library, "generativeqc_application_precision_version_v2", None
            )
            if query is None:
                raise NotImplementedError(
                    "native library lacks method precision transport"
                )
            query.argtypes, query.restype = [], ctypes.c_uint32
            if query() != 2:
                raise NotImplementedError(
                    "unsupported native method precision transport"
                )
        if self._ks_options is not None:
            query = self._library.generativeqc_ks_options_version
            query.argtypes, query.restype = [], ctypes.c_uint32
            self._ks_options_version = query()

            if self._ks_options_version != 1:
                raise NotImplementedError(
                    "native library does not support the current semantic KS execution-plan ABI"
                )
            if self._ks_options._precision_budget is not None:
                if self._application_precision_budget is not None:
                    raise ValueError(
                        "application precision must have one method/KS transport owner"
                    )
                query = getattr(
                    self._library, "generativeqc_application_precision_version_v1", None
                )
                if query is None:
                    raise NotImplementedError(
                        "native library lacks application precision transport"
                    )
                query.argtypes, query.restype = [], ctypes.c_uint32
                if query() != 1:
                    raise NotImplementedError(
                        "unsupported native application precision transport"
                    )
                if self._precision_mode != _native.PRECISION_AUTO:
                    raise ValueError("application precision transport requires AUTO")

        available = ctypes.c_int32()
        _native.check(
            self._library,
            self._library.generativeqc_method_available(
                self._method, ctypes.byref(available)
            ),
        )
        if not available.value:
            raise NotImplementedError(
                f"method {method!r} is reserved but not implemented"
            )
        self._capabilities = _native_method_capabilities(
            self._library, self._method_name, self._method
        )
        from ._scf_defaults_native import default_controls

        convergence_defaults = default_controls(self)
        if energy_tolerance is None:
            self._energy_tolerance = convergence_defaults["energy_tolerance"]
        if density_tolerance is None:
            self._density_tolerance = convergence_defaults["density_tolerance"]
        if self._automatic_libxc_name is not None:
            self._capabilities = replace(
                self._capabilities, supported_properties=frozenset({"energy"})
            )
        if density_fitting_mode in (
            _native.DENSITY_FITTING_CORRELATION_CUDA,
            _native.DENSITY_FITTING_FULL_CUDA,
        ):
            self._capabilities = replace(self._capabilities, supports_batch=False)
        from ._cpu_force_resources import (
            qualified_basis,
            qualified_direct_semilocal_context,
        )

        basis_has_ecp = isinstance(self._basis, BasisSet) and any(
            element.ecp_core_electrons for element in self._basis.elements
        )
        from .ks import (
            cpu_stationary_all_electron_force_eligible,
            find_host_range_point,
            stationary_second_order_eligible,
        )

        cpu_composed_all_electron_force = (
            self._device_name == "cpu"
            and not basis_has_ecp
            and self._automatic_libxc_name is None
            and self._ks_options is not None
            and cpu_stationary_all_electron_force_eligible(
                self._ks_options.method_ir,
                dispersion_method_ir=self._dispersion_method_ir,
            )
        )
        if (
            cpu_composed_all_electron_force
            and self._ks_options.execution_plan.nonlocal_correlation is not None
        ):
            cpu_composed_all_electron_force = (
                self._basis == "sto-3g"
                if isinstance(self._basis, str)
                else all(
                    shell.angular_momentum <= 1
                    for element in self._basis.elements
                    for shell in element.shells
                )
            )
        cpu_direct_semilocal_force = qualified_direct_semilocal_context(self)
        libxc_point = (
            find_host_range_point(self._ks_options.execution_plan)
            if self._device_name == "cuda" and self._ks_options is not None
            else None
        )
        self._cuda_libxc_recipe = libxc_point is not None
        wb97x_df = (
            libxc_point is not None
            and libxc_point.plan.method.identifier == "WB97X"
            and self._ks_options.method_ir.spin == "unpolarized"
            and density_fitting_mode == _native.DENSITY_FITTING_CUDA
            and self._auxiliary_basis is not None
            and self._representation_name == "spherical"
            and self._dispersion_method_ir is None
        )
        automatic_cuda_force = False
        if (
            (self._automatic_libxc_name is not None or self._cuda_libxc_recipe)
            and self._device_name == "cuda"
            and self._precision_mode == _native.PRECISION_FP64
            and (density_fitting_mode == _native.DENSITY_FITTING_NONE or wb97x_df)
            and self._ks_options.xc_schedule == "device_fused"
            and not basis_has_ecp
        ):
            from .resources_ks import native_cuda_stationary_model_available

            automatic_cuda_force = native_cuda_stationary_model_available(
                self._library,
                self._ks_options,
                precision="fp64",
                max_iterations=self._max_iterations,
                diis_history=self._diis_history,
                energy_tolerance=self._energy_tolerance,
                density_tolerance=self._density_tolerance,
                screening_tolerance=self._screening_tolerance,
                fitted=(
                    self._density_fitting_memory_budget_bytes,
                    self._density_fitting_relative_threshold,
                )
                if wb97x_df
                else None,
            )
        semilocal_force = (
            (
                (self._automatic_libxc_name is None and not self._cuda_libxc_recipe)
                or cpu_direct_semilocal_force
                or automatic_cuda_force
            )
            and self._ks_options is not None
            and self._ks_options.coefficients == (1.0, 1.0, 0.0)
            and not (
                self._device_name == "cuda"
                and self._ks_options.execution_plan.nonlocal_correlation is not None
            )
            and not (
                basis_has_ecp
                and any(
                    isinstance(primitive, DispersionCorrectionPrimitive)
                    and isinstance(primitive.specification, D4Spec)
                    for primitive in (
                        self._dispersion_method_ir or self._ks_options.method_ir
                    ).primitives
                )
            )
            and (
                self._device_name == "cuda"
                or (
                    self._device_name == "cpu"
                    and (qualified_basis(self._basis) or cpu_direct_semilocal_force)
                )
            )
        )
        from .ks import (
            cuda_global_hybrid_force_eligible,
            cuda_mixed_density_fitted_force_eligible,
            cuda_nonlocal_force_basis_eligible,
            cuda_range_only_force_basis_eligible,
            mixed_density_fitted_force_eligible,
            split_hybrid_df_force_admitted,
        )

        cuda_hybrid_force = (
            self._device_name == "cuda"
            and not basis_has_ecp
            and self._ks_options is not None
            and self._ks_options.xc_schedule == "device_fused"
            and cuda_global_hybrid_force_eligible(self._ks_options.method_ir)
        )
        cuda_nonlocal_force = (
            self._device_name == "cuda"
            and not self._cuda_libxc_recipe
            and not basis_has_ecp
            and self._ks_options is not None
            and self._ks_options.execution_plan.nonlocal_correlation is not None
            and self._ks_options.has_range_exchange
            and cuda_nonlocal_force_basis_eligible(self._basis)
        )
        from ._df_precision import fitted_scf_budget_admitted

        fitted_budget = fitted_scf_budget_admitted(
            self, self._application_precision_budget
        )
        fitted_pbe_auto = False
        if (
            self._device_name == "cuda"
            and self._precision_mode == _native.PRECISION_AUTO
            and density_fitting_mode
            in (_native.DENSITY_FITTING_CUDA, _native.DENSITY_FITTING_AUTO)
            and not basis_has_ecp
            and self._application_precision_budget is None
            and self._dispersion_method_ir is None
            and self._automatic_libxc_name is None
            and self._ks_options is not None
            and not self._ks_options.uses_host_xc_schedule
        ):
            from generativeqc_compiler.method import resolve_method

            fitted_pbe_auto = (
                self._ks_options.method_ir.identity
                == resolve_method("PBE", spin="unpolarized").identity
            )
        density_fitted_force = (
            self._compiled_user_xc is None
            and density_fitting_mode != _native.DENSITY_FITTING_NONE
            and (self._precision_mode == _native.PRECISION_FP64 or fitted_budget)
            and not basis_has_ecp
            and self._automatic_libxc_name is None
            and self._density_fitted_composite_force_eligible()
            and self._ks_options is not None
            and split_hybrid_df_force_admitted(
                self._ks_options.method_ir,
                backend=self._device_name,
                xc_schedule=self._ks_options.xc_schedule,
            )
            and (
                (
                    self._ks_options.execution_plan.nonlocal_correlation is None
                    and all(
                        term.operator == "full-range"
                        for term in self._ks_options.execution_plan.exchange
                    )
                )
                or (
                    self._device_name == "cuda"
                    and self._ks_options.xc_schedule == "device_fused"
                    and cuda_nonlocal_force_basis_eligible(self._basis)
                    and (
                        self._ks_options.execution_plan.nonlocal_correlation is not None
                        or (
                            self._precision_mode == _native.PRECISION_FP64
                            and cuda_range_only_force_basis_eligible(self._basis)
                        )
                    )
                    and cuda_mixed_density_fitted_force_eligible(
                        self._ks_options.method_ir
                    )
                )
                or (
                    self._device_name == "cpu"
                    and mixed_density_fitted_force_eligible(
                        self._ks_options.method_ir, backend="cpu"
                    )
                )
            )
            and (self._device_name == "cpu" or self._device_name == "cuda")
        )
        if (
            self._capabilities.family == "density_functional"
            and (
                (
                    density_fitting_mode == _native.DENSITY_FITTING_NONE
                    and (
                        semilocal_force
                        or automatic_cuda_force
                        or cpu_composed_all_electron_force
                        or cuda_hybrid_force
                        or cuda_nonlocal_force
                    )
                )
                or (wb97x_df and automatic_cuda_force)
                or density_fitted_force
                or (
                    self._ks_options is not None
                    and self._ks_options.exchange_provider == "cosx-v1"
                )
            )
            and not (
                self._device_name == "cuda"
                and basis_has_ecp
                and not qualified_basis(self._basis)
            )
            and self._method in _method_manifest.NATIVE_DFT_METHOD_IDS
        ):
            # Python public capability layered on the native KS prepared owner
            # plus the backend's compiled stationary gradient consumer.
            # Keep the backend-neutral C registry conservative.
            # ECP promotion admits s/p/d on CPU and s/p on CUDA, in both layouts. The shared
            # nine-source consumer also enforces shape, byte and work caps;
            # higher-angular ECP domains remain energy-only.
            self._capabilities = replace(
                self._capabilities,
                supported_properties=self._capabilities.supported_properties
                | {"forces"},
            )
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
        from ._named_ks import matches_catalog_method
        from .ks import (
            cuda_pbe_range_stationary_second_order_eligible,
            cuda_semilocal_stationary_second_order_eligible,
            full_range_stationary_second_order_eligible,
        )

        graph = None if self._ks_options is None else self._ks_options.method_ir
        spin_suffix = (
            "uks" if graph is not None and graph.spin == "polarized" else "rks"
        )
        native_cpu_b3lyp = (
            self._device_name == "cpu"
            and graph is not None
            and (
                matches_catalog_method(
                    self._library,
                    graph,
                    f"b3lyp-{spin_suffix}",
                    _native.BACKEND_CPU_REFERENCE,
                    legacy_identifier="B3LYP",
                )
            )
        )
        self._composite_rks_second_order = graph is not None and (
            (
                self._ks_options.has_nonlocal_correlation
                and matches_catalog_method(
                    self._library,
                    graph,
                    f"wb97m-v-{spin_suffix}",
                    _native.BACKEND_CPU_REFERENCE
                    if device == "cpu"
                    else _native.BACKEND_CUDA,
                    legacy_identifier="WB97M-V",
                )
            )
            or (
                self._device_name == "cpu"
                and (not basis_has_ecp or native_cpu_b3lyp)
                and density_fitting_mode == _native.DENSITY_FITTING_NONE
                and full_range_stationary_second_order_eligible(
                    self._ks_options.method_ir
                )
            )
        )
        self._cuda_r2scan_stationary = False
        self._cuda_pbe_range_stationary = False
        self._cuda_split_hybrid_stationary: tuple[str, str] | None = None
        self._cuda_direct_hybrid_energy_plan = False
        cuda_named_correction = False
        cuda_intrinsic_pbe_d4 = False
        if (
            self._device_name == "cuda"
            and self._precision_mode == _native.PRECISION_FP64
            and self._ks_options is not None
            and not self._ks_options.uses_host_xc_schedule
            and self._application_precision_budget is None
            and self._automatic_libxc_name is None
            and (
                self._ks_options.grid is None
                or self._ks_options.grid.partition_iterations == 3
            )
        ):
            from ._named_ks import select_named_program
            from ._native_hessian import (
                canonical_cuda_split_hybrid_domain,
                has_cuda_r2scan_stationary_domain,
            )
            from .ks import is_canonical_r2scan_rvv10

            graph = self.method_ir
            electronic = self._ks_options.method_ir
            self._cuda_pbe_range_stationary = (
                self._dispersion_method_ir is None
                and density_fitting_mode
                in (
                    _native.DENSITY_FITTING_NONE,
                    _native.DENSITY_FITTING_CUDA,
                )
                and hasattr(self._library, "generativeqc_resource_ks_cuda_rebuild_v1")
                and cuda_pbe_range_stationary_second_order_eligible(electronic)
            )
            self._cuda_direct_hybrid_energy_plan = (
                density_fitting_mode == _native.DENSITY_FITTING_NONE
                and self._dispersion_method_ir is None
                and bool(self._ks_options.coefficients[2])
                and cuda_semilocal_stationary_second_order_eligible(electronic)
            )
            split_domain = canonical_cuda_split_hybrid_domain(self._library, graph)
            if (
                split_domain is not None
                and self._dispersion_method_ir is None
                and (
                    density_fitting_mode == _native.DENSITY_FITTING_NONE
                    or (
                        density_fitting_mode == _native.DENSITY_FITTING_CUDA
                        and self._auxiliary_basis is not None
                    )
                )
            ):
                self._cuda_split_hybrid_stationary = (graph.identifier, split_domain)
            variational_available = has_cuda_r2scan_stationary_domain(self._library)
            canonical_r2scan, canonical_composite = (
                _cuda_r2scan_stationary_catalog_matches(
                    self._library, graph, electronic
                )
                if variational_available
                else (False, False)
            )
            if self._dispersion_method_ir is not None and (
                canonical_r2scan
                or cuda_semilocal_stationary_second_order_eligible(electronic)
            ):
                # The linked endpoint cannot see standalone Python correction
                # owners. Admit only an exact catalog-backed full graph.
                cuda_named_correction = (
                    select_named_program(self._library, graph, _native.BACKEND_CUDA)
                    is not None
                )
            cuda_intrinsic_pbe_d4 = self._method == _native.METHOD_PBE_D4_RKS and (
                graph.semantic_payload()
                == resolve_method(
                    "PBE-D4(BJ-EEQ-ATM)", spin="unpolarized"
                ).semantic_payload()
            )
            self._cuda_r2scan_stationary = (
                canonical_composite
                or (
                    canonical_r2scan
                    and (self._dispersion_method_ir is None or cuda_named_correction)
                )
                or (
                    variational_available
                    and self._dispersion_method_ir is None
                    and is_canonical_r2scan_rvv10(electronic)
                    and (
                        self._ks_options.nonlocal_grid is None
                        or self._ks_options.nonlocal_grid.partition_iterations == 3
                    )
                )
            )
        self._cuda_intrinsic_pbe_d4 = cuda_intrinsic_pbe_d4
        self._cuda_named_correction = cuda_named_correction
        self._cuda_rks_second_order = (
            self._device_name == "cuda"
            and self._ks_options is not None
            and (
                self._composite_rks_second_order
                or (
                    density_fitting_mode
                    in (
                        _native.DENSITY_FITTING_NONE,
                        _native.DENSITY_FITTING_CUDA,
                        _native.DENSITY_FITTING_AUTO,
                    )
                    and (
                        self._cuda_r2scan_stationary
                        or self._cuda_pbe_range_stationary
                        or self._cuda_split_hybrid_stationary is not None
                        or cuda_intrinsic_pbe_d4
                        or cuda_semilocal_stationary_second_order_eligible(
                            self._ks_options.method_ir
                        )
                    )
                )
            )
        )
        # AUTO is only a preconvergence policy. The native Hessian requires
        # proof of a fresh FP64 Fock from the accepted SCF generation.
        auto_cuda_second_order = (
            self._device_name == "cuda"
            and self._cuda_rks_second_order
            and self._precision_mode == _native.PRECISION_AUTO
            and (
                density_fitting_mode == _native.DENSITY_FITTING_NONE or fitted_pbe_auto
            )
            and not basis_has_ecp
            and self._application_precision_budget is None
            and self._dispersion_method_ir is None
            and not cuda_intrinsic_pbe_d4
            and self._method != _native.METHOD_PBE_D4_RKS
            and not self._ks_options.uses_host_xc_schedule
        )
        stationary_semilocal = self._ks_options is not None and (
            stationary_second_order_eligible(self._ks_options.method_ir)
        )
        # Without a separately qualified composite route, UKS depends on the
        # native library's exact total-method binding, not a Python name list.
        native_cpu_exact_uks = (
            self._device_name == "cpu"
            and not basis_has_ecp
            and density_fitting_mode == _native.DENSITY_FITTING_NONE
            and self._ks_options is not None
            and self._ks_options.method_ir.spin == "polarized"
            and not self._composite_rks_second_order
        )
        second_order_context = (
            (self._device_name == "cpu" or self._cuda_rks_second_order)
            and (
                self._cuda_rks_second_order
                or not self._ks_options
                or not self._ks_options.has_separate_nonlocal_grid
            )
            and (
                not basis_has_ecp
                or self._composite_rks_second_order
                or self._cuda_rks_second_order
            )
            and (
                density_fitting_mode == _native.DENSITY_FITTING_NONE
                or self._composite_rks_second_order
                or self._cuda_rks_second_order
            )
            and (
                self._precision_mode == _native.PRECISION_FP64 or auto_cuda_second_order
            )
            and self._automatic_libxc_name is None
            and second_order_basis
            and self._ks_options is not None
            and (
                stationary_semilocal
                or self._composite_rks_second_order
                or self._cuda_rks_second_order
                or native_cpu_exact_uks
            )
        )
        # Canonical B3LYP uses the exact linked CPU closure, never a silent JIT
        # substitute when the installed native package omits that closure.
        self._native_cpu_second_order = (
            self._composite_rks_second_order and native_cpu_b3lyp
        )
        if (
            second_order_context
            and self._device_name == "cpu"
            and (
                stationary_semilocal
                or native_cpu_exact_uks
                or (
                    self._composite_rks_second_order
                    and graph.spin == "unpolarized"
                    and matches_catalog_method(
                        self._library,
                        graph,
                        "pbe0-rks",
                        _native.BACKEND_CPU_REFERENCE,
                        legacy_identifier="PBE0",
                    )
                )
            )
        ):
            # Only previously qualified contexts retain a compatibility route
            # when the package lacks its exact physical binding.
            from ._native_cpu_hessian import linked_method

            self._native_cpu_second_order = linked_method(
                self._library, self.method_ir.identity
            )
        if (
            self._compiled_user_xc is not None
            and self._compiled_user_xc.response_order == 2
            and self._device_name == "cpu"
            and self._precision_mode == _native.PRECISION_FP64
            and density_fitting_mode == _native.DENSITY_FITTING_NONE
            and not basis_has_ecp
            and self._dispersion_method_ir is None
        ):
            from ._native_cpu_hessian import compiled_expression_available

            self._native_cpu_second_order = compiled_expression_available(self._library)
        self._native_cpu_scalar_only_second_order = self._native_cpu_second_order and (
            self._composite_rks_second_order
            or native_cpu_exact_uks
            or self._compiled_user_xc is not None
        )
        self._d3_second_order_spec = None
        if (
            self._dispersion_method_ir is not None
            and self._device_name == "cpu"
            and self._ks_options is not None
            and (
                full_range_stationary_second_order_eligible(self._ks_options.method_ir)
                or self._native_cpu_second_order
            )
        ):
            from .d3_hessian import second_order_spec

            self._d3_second_order_spec = second_order_spec(self._dispersion_method_ir)
        # Public second-order endpoints require an admitted native or explicit
        # composite owner; never fall back to the legacy Cartesian Python RKS
        # Hessian controller when the linked native owner is absent.
        public_rks_second_order = (
            self._compiled_user_xc is not None and self._native_cpu_second_order
        ) or (
            second_order_context
            and (not native_cpu_exact_uks or self._native_cpu_second_order)
            and (
                self._dispersion_method_ir is None
                or self._d3_second_order_spec is not None
                or self._cuda_r2scan_stationary
                or cuda_named_correction
            )
            and (
                self._native_cpu_second_order
                or self._composite_rks_second_order
                or self._cuda_rks_second_order
            )
        )
        self._cuda_hessian_package_error = None
        if public_rks_second_order and self._device_name == "cuda":
            from ._native_hessian import cuda_hessian_bridge

            try:
                cuda_hessian_bridge(self._library)
            except NotImplementedError as error:
                self._cuda_hessian_package_error = str(error)
        if public_rks_second_order and self._cuda_hessian_package_error is None:
            self._capabilities = replace(
                self._capabilities,
                supported_second_order=frozenset(("hvp", "hessian")),
            )
        if (
            self._method in _COUPLED_CLUSTER_METHODS
            and not intrinsic_df_rccsdt
            and not unrestricted_correlated
        ):
            if density_fitting_mode != _native.DENSITY_FITTING_NONE:
                raise NotImplementedError(
                    "native coupled-cluster density fitting is not implemented"
                )
            if auxiliary_basis is not None:
                raise ValueError(
                    "conventional coupled-cluster methods do not accept an auxiliary basis"
                )
        if self._capabilities.family == "density_functional":
            if (
                self._precision_mode == _native.PRECISION_AUTO
                and self._device_name != "cuda"
            ):
                raise NotImplementedError(
                    "DFT automatic precision currently requires CUDA"
                )
            if density_fitting_mode != _native.DENSITY_FITTING_NONE:
                # DF changes the Hamiltonian. Keep its backend explicit; the
                # stationary force consumer is admitted only through the
                # token-bound auxiliary/metric-response provider above.
                if self._precision_mode != _native.PRECISION_FP64 and not (
                    fitted_budget or fitted_pbe_auto
                ):
                    raise NotImplementedError(
                        "DFT density fitting requires precision='fp64'"
                    )
                if (
                    density_fitting_mode == _native.DENSITY_FITTING_CPU_REFERENCE
                    and device != "cpu"
                ) or (
                    density_fitting_mode == _native.DENSITY_FITTING_CUDA
                    and device != "cuda"
                ):
                    raise ValueError(
                        "DFT density-fitting backend must match device; use 'auto' to follow it"
                    )
            if target_accuracy is not None:
                raise NotImplementedError(
                    "DFT accuracy-model identities are not implemented yet"
                )

        restricted = self._method == _native.METHOD_RHF or (
            self._ks_options is not None
            and self._ks_options.method_ir.spin == "unpolarized"
        )
        if self._automatic_initial_guess:
            from .initial_guess import (
                automatic_initial_guess_candidate,
            )

            candidate, self._native_automatic_initial_guess_kind = (
                automatic_initial_guess_candidate(
                    self,
                    restricted=restricted,
                    has_ecp=False,
                )
            )
            if candidate is not None:
                # Unused ECP records do not change the target. CUDA checks actual
                # atoms in initial_guess_for_systems; CPU resolves each native item.
                self._initial_guess = candidate

        if self._initial_guess is not None:
            from .initial_guess import (
                _initial_guess_precision,
                require_initial_guess_library,
            )

            minao = self._initial_guess.kind in ("minao", "huckel")
            if self._native_automatic_initial_guess_kind is None:
                # Explicit choices have not passed automatic model admission.
                backend_ok = self._device_name == "cpu" or (
                    minao
                    and self._device_name == "cuda"
                    and (
                        self._capabilities.family == "density_functional"
                        or (
                            self._initial_guess.kind == "huckel"
                            and self._method == _native.METHOD_RHF
                        )
                    )
                )
                if (
                    not backend_ok
                    or (
                        _initial_guess_precision(self)
                        if minao
                        else self._precision_mode
                    )
                    != _native.PRECISION_FP64
                    or (
                        self._density_fitting_mode != _native.DENSITY_FITTING_NONE
                        and self._initial_guess.kind != "huckel"
                    )
                    or not restricted
                    or (basis_has_ecp and not self._automatic_initial_guess)
                    or self._capabilities.family
                    not in ("hartree_fock", "density_functional")
                ):
                    raise NotImplementedError(
                        "MINAO requires FP64 all-electron restricted exact CPU HF/KS or CUDA KS; Huckel also supports CUDA RHF and restricted DF HF/KS"
                        if minao
                        else "preliminary SCF requires CPU FP64 all-electron restricted exact HF/KS"
                    )
            if not self._automatic_initial_guess:
                require_initial_guess_library(self._library)
            self._capabilities = replace(
                self._capabilities,
                supported_properties=(
                    self._capabilities.supported_properties
                    if minao
                    else frozenset({"energy"})
                ),
                supported_second_order=(
                    self._capabilities.supported_second_order
                    if self._automatic_initial_guess
                    else frozenset()
                ),
            )

    def _density_fitted_composite_force_eligible(self) -> bool:
        """Keep DF correction admission separate from fitted electronic forces.

        Only the canonical r2SCAN-3c graph has a qualified, additive D4+gCP
        gradient owner. The constructor already binds its defining basis;
        compare the full canonical manifest as well as its public name.
        Other corrected DF methods remain energy-only until qualified.
        """
        # The legacy PBE-D4 selector owns dispersion even though it has no
        # separate MethodIR correction. Do not send that full graph through
        # the electronic-only split-hybrid force predicate.
        if self._method == _native.METHOD_PBE_D4_RKS:
            return False
        graph = self._dispersion_method_ir
        if graph is None:
            return True
        if graph.identifier != "R2SCAN-3c":
            return False
        from ._named_ks import matches_bound_catalog_manifest

        selector = "r2scan-3c-uks" if graph.spin == "polarized" else "r2scan-3c-rks"
        return matches_bound_catalog_manifest(
            self._library, graph, selector, self._backend, legacy_identifier="R2SCAN-3c"
        )

    def _default_properties(
        self, *, batch: bool = False, native_forces: bool = False
    ) -> frozenset[str]:
        """New bounded CPU forces are opt-in; retain established defaults."""
        from ._cpu_force_resources import qualified_direct_semilocal_context

        if (
            self._method
            in (
                _native.METHOD_RCCSD,
                _native.METHOD_UMP2,
                _native.METHOD_UCCSD,
                _native.METHOD_UCCSD_T,
            )
            or (
                not batch
                and self._method == _native.METHOD_MP2
                and self._density_fitting_mode != _native.DENSITY_FITTING_NONE
            )
            or qualified_direct_semilocal_context(self)
            or self._automatic_libxc_name is not None
            or self._cuda_libxc_recipe
            or (
                self._cpu_packed_eri_maximum_bytes and self._resource_budget is not None
            )
        ):
            return frozenset({"energy"})
        supported = self._capabilities.supported_properties
        if (
            native_forces
            and self._capabilities.family == "density_functional"
            and isinstance(self._basis, BasisSet)
            and any(element.ecp_core_electrons for element in self._basis.elements)
        ):
            # ECP method metadata also covers the narrower compatibility owner.
            # Only the actual prepared provider can extend its default outputs;
            # this must not widen that Python consumer's angular/resource domain.
            return supported | {"forces"}
        return supported

    def _resource_properties(self, properties: typing.Any) -> frozenset[str]:
        """Validate an output request before building its capacity contract."""
        if properties is None:
            return (
                frozenset({"energy"})
                if self._cpu_packed_eri_maximum_bytes
                else self._default_properties()
            )
        if isinstance(properties, (str, bytes)):
            raise TypeError("properties must be an iterable of property names")
        requested = frozenset(properties)
        if "energy" not in requested:
            raise ValueError("properties must include 'energy'")
        unsupported = requested - self._capabilities.supported_properties
        if unsupported and not (
            unsupported == {"forces"}
            and self._capabilities.family == "density_functional"
        ):
            raise ValueError(self._unsupported_properties_message(unsupported))
        return requested

    def _unsupported_properties_message(self, properties: Iterable[str]) -> str:
        """Identify physical MethodIR rather than mistaking its carrier for chemistry.

        Prepared owners can reject a narrower derivative domain than the method
        registry. Include the execution context without claiming a particular
        missing source or granting force support from conservative metadata.
        """
        graph = self.method_ir
        method = self._method_name if graph is None else graph.identifier
        context = ""
        if graph is not None:
            context = (
                f" (MethodIR {graph.manifest_identity}; "
                f"carrier {self._native_method_name!r}; "
                f"{self._device_name}/{self._representation_name} derivative domain)"
            )
        return f"method {method!r}{context} does not support properties: " + ", ".join(
            sorted(properties)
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

    def _context_descriptor(self) -> _native.ContextDescriptor:
        return _native.ContextDescriptor(
            ctypes.sizeof(_native.ContextDescriptor),
            _native.ABI_VERSION,
            self._device_id,
            self._backend,
        )

    def _supports_fitted_ecp_basis(self) -> bool:
        """Allow creating an ECP system for a native fitted KS admission check."""
        # A CPU ECP system describes only the orbital Hamiltonian. Let the
        # prepared owner authenticate the actual method, auxiliary and bounds.
        # Composite methods and user-composed hybrids can share a semilocal
        # native carrier, so authenticate canonical LDA/PBE identity rather
        # than relying on carrier or method spelling.
        cpu_auto_semilocal_ecp = False
        if (
            self._device_name == "cpu"
            and self._capabilities.family == "density_functional"
            and self._density_fitting_mode == _native.DENSITY_FITTING_AUTO
            and self._precision_mode == _native.PRECISION_FP64
            and self._auxiliary_basis is not None
            and self._dispersion_method_ir is None
            and self._ks_options is not None
            and self._method
            in (
                _native.METHOD_LDA_RKS,
                _native.METHOD_LDA_UKS,
                _native.METHOD_PBE_RKS,
                _native.METHOD_PBE_UKS,
            )
        ):
            from .ks import resolve_ks_method

            semilocal_identities = frozenset(
                resolve_ks_method(selector)[0].identity
                for selector in ("lda-rks", "lda-uks", "pbe-rks", "pbe-uks")
            )
            cpu_auto_semilocal_ecp = (
                self._ks_options.method_ir.identity in semilocal_identities
            )
        return (
            (
                self._device_name == "cpu"
                and self._capabilities.family == "density_functional"
                and self._density_fitting_mode == _native.DENSITY_FITTING_CPU_REFERENCE
            )
            or cpu_auto_semilocal_ecp
            or self._composite_rks_second_order
            or (
                self._cuda_rks_second_order
                and self._precision_mode == _native.PRECISION_FP64
            )
        )

    def _method_descriptor(
        self,
        auxiliary_basis: ctypes.c_void_p | None = None,
        *,
        resource_plan: typing.Any = None,
        ks_options: typing.Any = None,
        systems: typing.Any = None,
    ) -> _native.MethodDescriptor:
        df_budget = self._density_fitting_memory_budget_bytes
        if resource_plan is not None and self._method in _HF_METHODS:
            request = next(r for r in resource_plan.requests if r.name == "hf")
            chosen = dict(resource_plan.selections)["hf"]
            candidate = next(c for c in request.candidates if c.name == chosen)
            df_budget = int(
                dict(candidate.decisions).get(
                    "density_fitting_memory_budget_bytes", df_budget
                )
            )
        budget = getattr(self, "_application_precision_budget", None)
        if budget is None:
            budget = getattr(self, "_correlation_convergence_budget", None)
        preconvergence = getattr(self, "_correlation_preconvergence", None)
        descriptor_type = (
            _native.CorrelationExecutionMethodDescriptor
            if preconvergence is not None
            else _native.ApplicationPrecisionMethodDescriptor
            if budget is not None
            else _native.MethodDescriptor
        )
        descriptor = descriptor_type(
            ctypes.sizeof(descriptor_type),
            _native.ABI_VERSION,
            self._method,
            self._max_iterations,
            self._diis_history,
            self._energy_tolerance,
            self._density_tolerance,
            self._screening_tolerance,
            self._density_fitting_mode,
            auxiliary_basis,
            self._density_fitting_relative_threshold,
            df_budget,
            self._precision_mode,
            self._correlation_memory_budget_bytes,
            self._mp2_denominator_threshold,
        )
        active_ks_options = self._ks_options if ks_options is None else ks_options
        if active_ks_options is not None and self._ks_options_version >= 1:
            from .ks import native_ks_options

            ao_cache_bytes = None
            if self._device_name == "cpu" and resource_plan is not None:
                from .resources_ks import selected_cpu_ao_cache_bytes

                ao_cache_bytes = selected_cpu_ao_cache_bytes(resource_plan)
            elif self._device_name == "cpu" and hasattr(
                self._library, "generativeqc_resource_ks_cpu_fleet_v2"
            ):
                from generativeqc_compiler.common.resources import MAX_BYTES

                # No modeled owner to reserve: native still checks physical
                # headroom before admitting a large optional cache.
                ao_cache_bytes = MAX_BYTES
            descriptor.ks_options = ctypes.pointer(
                native_ks_options(
                    active_ks_options,
                    library=self._library,
                    backend=self._backend,
                    cpu_ao_cache_bytes=ao_cache_bytes,
                )
            )
        if self._method in _COUPLED_CLUSTER_METHODS:
            descriptor.ccsd_max_iterations = self._ccsd_max_iterations
            descriptor.ccsd_diis_history = self._ccsd_diis_history
            descriptor.ccsd_energy_tolerance = self._ccsd_energy_tolerance
            descriptor.ccsd_residual_tolerance = self._ccsd_residual_tolerance
            descriptor.ccsd_denominator_threshold = self._ccsd_denominator_threshold
            descriptor.ccsd_damping = self._ccsd_damping
            descriptor.ccsd_level_shift = self._ccsd_level_shift
            descriptor.ccsd_frozen_core = self._ccsd_frozen_core
        from .initial_guess import (
            _uses_native_automatic_cpu,
            initial_guess_for_systems,
        )

        policy = initial_guess_for_systems(self, systems)
        if policy is not None:
            descriptor.initial_guess = ctypes.pointer(
                policy.native(automatic_cpu=_uses_native_automatic_cpu(self))
            )
        if budget is not None:
            descriptor.application_energy_budget = budget.energy_abs
            descriptor.application_max_force_budget = budget.force_max_abs
            descriptor.application_rms_force_budget = budget.force_rms or 0.0
        if preconvergence is not None:
            descriptor.df_preconvergence = {"fp64": 1, "mixed": 2, "auto": 3}[
                preconvergence
            ]
        if budget is not None or preconvergence is not None:
            prefix = _native.MethodDescriptor.from_buffer(descriptor)
            prefix._extension_owner = descriptor
            return prefix
        return descriptor

    def _precision_provenance(
        self, calculation: ctypes.c_void_p, index: int | None = None
    ) -> dict | None:
        """Read a calculation's policy, or an input-indexed batch item's policy.

        Returns ``None`` only when no completed execution has populated the
        record yet (the native getter reports
        :data:`STATUS_PRECISION_UNAVAILABLE`).
        """
        name = (
            "generativeqc_calculation_get_precision_provenance"
            if index is None
            else "generativeqc_batch_get_precision_provenance"
        )
        getter = getattr(self._library, name)
        provenance = _native.PrecisionProvenance(
            ctypes.sizeof(_native.PrecisionProvenance), _native.ABI_VERSION
        )
        arguments = (calculation,) if index is None else (calculation, index)
        status = getter(*arguments, ctypes.byref(provenance))
        if status == _native.STATUS_PRECISION_UNAVAILABLE:
            return None
        _native.check(self._library, status)
        return {
            "policy_version": provenance.policy_version,
            "requested_mode": (
                "auto"
                if provenance.requested_mode == _native.PRECISION_AUTO
                else "fp64"
            ),
            "effective_bits": provenance.effective_bits,
            "mixed_precision_fock_threshold": provenance.mixed_precision_fock_threshold,
            "strict_refinement_applied": bool(provenance.strict_refinement_applied),
            "mixed_precision_reserved_error": (
                provenance.mixed_precision_reserved_error
            ),
            "refinement_iterations": provenance.refinement_iterations,
            "mixed_stage_fock_builds": provenance.mixed_stage_fock_builds,
            "strict_stage_fock_builds": provenance.strict_stage_fock_builds,
            "post_scf_fock_builds": provenance.post_scf_fock_builds,
            "execution_retries": provenance.execution_retries,
            "mixed_admission_census": provenance.mixed_admission_census,
            "final_residual_audits": provenance.final_residual_audits,
            "skipped_final_fock_builds": provenance.skipped_final_fock_builds,
            "operator_work_counters_valid": bool(
                provenance.operator_work_counters_valid
            ),
        }

    def _precision_report(
        self, calculation: ctypes.c_void_p, index: int | None = None
    ) -> dict | None:
        """Expose aggregate provenance plus execution-owned detailed work."""

        from ._precision_work import (
            merge_precision_work,
            query_gradient_precision,
            query_precision_work,
        )

        report = merge_precision_work(
            self._precision_provenance(calculation, index),
            query_precision_work(self._library, calculation, index=index),
        )
        gradient = query_gradient_precision(self._library, calculation, index=index)
        if gradient is not None:
            report = {**(report or {}), "gradient": gradient}
        return report

    def _incremental_direct_jk_diagnostic(
        self, calculation: ctypes.c_void_p, index: int | None = None
    ) -> dict | None:
        name = (
            "generativeqc_calculation_get_incremental_direct_jk_diagnostic"
            if index is None
            else "generativeqc_batch_get_incremental_direct_jk_diagnostic"
        )
        getter = getattr(self._library, name, None)
        if getter is None:
            return None
        value = _native.IncrementalDirectJkDiagnostic(
            ctypes.sizeof(_native.IncrementalDirectJkDiagnostic), _native.ABI_VERSION
        )
        arguments = (calculation,) if index is None else (calculation, index)
        status = getter(*arguments, ctypes.byref(value))
        if status == _native.STATUS_PRECISION_UNAVAILABLE:
            return None
        _native.check(self._library, status)
        return {
            "policy_version": value.policy_version,
            "requested": bool(value.requested),
            "active": bool(value.active),
            "quartet_work_counters_valid": bool(value.quartet_work_counters_valid),
            "anchor_full_builds": value.anchor_full_builds,
            "delta_builds": value.delta_builds,
            "periodic_rebuilds": value.periodic_rebuilds,
            "bypass_full_builds": value.bypass_full_builds,
            "post_scf_full_builds": value.post_scf_full_builds,
            "anchor_updates": value.anchor_updates,
            "max_abs_delta_density": value.max_abs_delta_density,
            "full_candidate_shell_quartets": value.full_candidate_shell_quartets,
            "full_rejected_shell_quartets": value.full_rejected_shell_quartets,
            "full_admitted_shell_quartets": value.full_admitted_shell_quartets,
            "full_admitted_quartet_tiles": value.full_admitted_quartet_tiles,
            "delta_candidate_shell_quartets": value.delta_candidate_shell_quartets,
            "delta_rejected_shell_quartets": value.delta_rejected_shell_quartets,
            "delta_admitted_shell_quartets": value.delta_admitted_shell_quartets,
            "delta_admitted_quartet_tiles": value.delta_admitted_quartet_tiles,
        }

    def _basis_for_atoms(
        self,
        atoms: Sequence[Atom],
        basis: str | Sequence[Shell] | None = None,
        *,
        operator: str | None = None,
        derivative_order: int = 0,
    ) -> BasisSet | tuple[Shell, ...]:
        """Admit immutable basis metadata without expanding native contractions."""
        selected_basis = self._basis if basis is None else basis
        if not isinstance(selected_basis, BasisSet):
            selected_basis = _snapshot_basis(selected_basis, self._representation_name)
        auxiliary = basis is not None
        selected_operator = operator or (
            "df_metric"
            if auxiliary
            else "df_three_center"
            if self._full_df_basis_consumer("df_three_center")
            else "eri"
        )
        require_basis(
            selected_basis,
            atoms,
            backend=self._density_fitting_backend() if auxiliary else self._device_name,
            operator=selected_operator,
            derivative_order=derivative_order,
            role="auxiliary" if auxiliary else "orbital",
            representation=selected_basis.representation
            if isinstance(selected_basis, BasisSet)
            else self._representation_name,
            consumer=self._auxiliary_basis_consumer(selected_operator, derivative_order)
            if auxiliary
            else self._full_df_basis_consumer(selected_operator, derivative_order),
        )
        return selected_basis

    def _shells_for_atoms(
        self,
        atoms: Sequence[Atom],
        basis: str | Sequence[Shell] | None = None,
        *,
        operator: str | None = None,
        derivative_order: int = 0,
    ) -> tuple[Shell, ...]:
        """Expand portable metadata for planning, custom bases and old libraries."""
        selected_basis = self._basis_for_atoms(
            atoms, basis, operator=operator, derivative_order=derivative_order
        )
        auxiliary = basis is not None
        selected_operator = operator or (
            "df_metric"
            if auxiliary
            else "df_three_center"
            if self._full_df_basis_consumer("df_three_center")
            else "eri"
        )
        return (
            selected_basis.shells_for(
                atoms,
                backend=self._density_fitting_backend()
                if auxiliary
                else self._device_name,
                operator=selected_operator,
                derivative_order=derivative_order,
                role="auxiliary" if auxiliary else "orbital",
                consumer=self._auxiliary_basis_consumer(
                    selected_operator, derivative_order
                )
                if auxiliary
                else self._full_df_basis_consumer(selected_operator, derivative_order),
            )
            if isinstance(selected_basis, BasisSet)
            else tuple(selected_basis)
        )

    def _density_fitting_backend(self) -> typing.Any:
        if self._density_fitting_mode == _native.DENSITY_FITTING_CPU_REFERENCE:
            return "cpu"
        if self._density_fitting_mode == _native.DENSITY_FITTING_CUDA:
            return "cuda"
        return self._device_name

    def _is_spherical_all_electron_basis(self) -> bool:
        """Return whether the bound orbital basis is all-electron real-spherical."""
        basis = self._basis
        if isinstance(basis, BasisSet):
            if basis.representation != "spherical":
                return False
            return all(
                not element.ecp_core_electrons and not element.ecp_data
                for element in basis.elements
            )
        return self._representation_name == "spherical"

    def _full_df_basis_consumer(
        self, operator: str, derivative_order: int = 0
    ) -> str | None:
        """Admit qualified Coulomb full-DF operator closures through g/h, not ERIs.

        Closed-shell full-DF MP2/DF-RCCSD(T) admits orbital g and auxiliary h for
        both values and first derivatives. Unrestricted all-electron real-spherical
        CUDA DF-UHF (#3203) admits values and first derivatives; full-DF UMP2
        admits energies through orbital g / auxiliary h while keeping forces
        bounded through orbital f (matching ``ump2_force.cpp``).
        """
        if (
            self._device_name != "cuda"
            or self._auxiliary_basis is None
            or operator
            not in (
                "overlap",
                "kinetic",
                "nuclear_attraction",
                "df_metric",
                "df_three_center",
            )
        ):
            return None
        if (
            self._density_fitting_mode == _native.DENSITY_FITTING_FULL_CUDA
            and self._method in (_native.METHOD_MP2, _native.METHOD_DF_RCCSD_T)
            and derivative_order in (0, 1)
        ):
            return "full_df"
        if (
            self._density_fitting_mode == _native.DENSITY_FITTING_FULL_CUDA
            and self._method == _native.METHOD_UMP2
            and derivative_order == 0
            and self._is_spherical_all_electron_basis()
        ):
            return "full_df"
        if (
            self._density_fitting_mode
            in (_native.DENSITY_FITTING_CUDA, _native.DENSITY_FITTING_AUTO)
            and self._method == _native.METHOD_UHF
            and derivative_order in (0, 1)
            and hasattr(self._library, "generativeqc_scf_auxiliary_system_create_v1")
            and self._is_spherical_all_electron_basis()
        ):
            return "full_df"
        return None

    def _auxiliary_basis_consumer(
        self, operator: str, derivative_order: int = 0
    ) -> str | None:
        """Select an explicitly linked auxiliary domain, never orbital admission.

        The physical correlation source and its nuclear pullback support
        auxiliary g shells. Both preflight and native shell expansion must
        use that same scoped policy. HF/KS uses a separate role for its complete
        value/first-derivative owner; older libraries retain their f boundary.
        """
        full_df = self._full_df_basis_consumer(operator, derivative_order)
        if full_df:
            return full_df
        if (
            operator in {"df_metric", "df_three_center"}
            and self._density_fitting_backend() == "cuda"
            and (
                self._method == _native.METHOD_DF_RCCSD_T
                or self._density_fitting_mode
                in (
                    _native.DENSITY_FITTING_CORRELATION_CUDA,
                    _native.DENSITY_FITTING_FULL_CUDA,
                )
            )
        ):
            return "correlation_df"
        if (
            operator in {"df_metric", "df_three_center"}
            and derivative_order == 0
            and self._density_fitting_backend() == "cuda"
            and self._device_name == "cuda"
            and getattr(self, "_composite_rks_second_order", False)
        ):
            return "wb97mv_df_values"
        if (
            operator in {"df_metric", "df_three_center"}
            and derivative_order in (0, 1)
            and self._device_name == "cuda"
            and self._density_fitting_mode
            in (_native.DENSITY_FITTING_CUDA, _native.DENSITY_FITTING_AUTO)
            and (
                self._method in (_native.METHOD_RHF, _native.METHOD_UHF)
                or self._ks_options is not None
            )
            and hasattr(self._library, "generativeqc_scf_auxiliary_system_create_v1")
        ):
            return "scf_df"
        return None

    def _model_signature(self) -> typing.Any:
        """Detect replacement of scientific input snapshots before prepared reuse."""
        budget = getattr(self, "_application_precision_budget", None)

        def identity(basis: typing.Any) -> typing.Any:
            if basis is None:
                return None
            if isinstance(basis, BasisSet):
                return basis.identity
            return canonical_hash(
                [
                    (
                        s.atom_index,
                        s.angular_momentum,
                        [
                            (float(p.exponent).hex(), float(p.coefficient).hex())
                            for p in s.primitives
                        ],
                    )
                    for s in basis
                ]
            )

        return canonical_hash(
            {
                "orbital": identity(self._basis),
                "auxiliary": identity(self._auxiliary_basis),
                "representation": self._basis_representation,
                "method": self._method,
                **(
                    {
                        "provider_initialization_allowance_bytes": self._provider_initialization_intent.allowance_bytes
                    }
                    if getattr(self, "_provider_initialization_intent", None)
                    is not None
                    else {}
                ),
                **(
                    {"ks_options": self._ks_options.to_payload()}
                    if self._ks_options
                    else {}
                ),
                **(
                    {
                        "dispersion_method_ir": self._dispersion_method_ir.to_payload(),
                        "dispersion_memory_budget_bytes": self._dispersion_memory_budget_bytes,
                    }
                    if self._dispersion_method_ir is not None
                    else {}
                ),
                **(
                    {
                        "correlation_memory_budget_bytes": self._correlation_memory_budget_bytes,
                        "mp2_denominator_threshold": self._mp2_denominator_threshold,
                    }
                    if self._method in {_native.METHOD_MP2, _native.METHOD_UMP2}
                    else {}
                ),
                **(
                    {
                        "correlation_memory_budget_bytes": self._correlation_memory_budget_bytes,
                        "ccsd_max_iterations": self._ccsd_max_iterations,
                        "ccsd_diis_history": self._ccsd_diis_history,
                        "ccsd_energy_tolerance": self._ccsd_energy_tolerance,
                        "ccsd_residual_tolerance": self._ccsd_residual_tolerance,
                        "ccsd_denominator_threshold": self._ccsd_denominator_threshold,
                        "ccsd_damping": self._ccsd_damping,
                        "ccsd_level_shift": self._ccsd_level_shift,
                        "ccsd_frozen_core": self._ccsd_frozen_core,
                    }
                    if self._method in _COUPLED_CLUSTER_METHODS
                    else {}
                ),
                "density_fitting": self._density_fitting_mode,
                "df_threshold": self._density_fitting_relative_threshold,
                "screening": self._screening_tolerance,
                "energy_tolerance": self._energy_tolerance,
                "density_tolerance": self._density_tolerance,
                "max_iterations": self._max_iterations,
                "diis_history": self._diis_history,
                "precision": self._precision_mode,
                **(
                    {
                        "application_precision_budget": (
                            budget.energy_abs,
                            budget.force_max_abs,
                            budget.force_rms,
                        )
                    }
                    if budget is not None
                    else {}
                ),
                **(
                    {
                        "correlation_convergence_budget": (
                            self._correlation_convergence_budget.energy_abs,
                            self._correlation_convergence_budget.force_max_abs,
                            self._correlation_convergence_budget.force_rms,
                        )
                    }
                    if getattr(self, "_correlation_convergence_budget", None)
                    is not None
                    else {}
                ),
                **(
                    {"correlation_preconvergence": self._correlation_preconvergence}
                    if getattr(self, "_correlation_preconvergence", None) is not None
                    else {}
                ),
                "target_accuracy": self._target_accuracy.to_dict()
                if self._target_accuracy
                else None,
            }
        )

    def basis_metadata(
        self, atoms: typing.Any, *, charge: typing.Any = 0, multiplicity: typing.Any = 1
    ) -> typing.Any:
        """Resolve complete orbital/auxiliary scientific identities for this model."""
        return self._basis_metadata_from_snapshot(
            atoms, charge=charge, multiplicity=multiplicity
        )

    def _basis_metadata_from_snapshot(
        self,
        atoms: typing.Any,
        *,
        charge: typing.Any = 0,
        multiplicity: typing.Any = 1,
        model_signature: typing.Any = None,
    ) -> typing.Any:
        """Resolve item metadata against one synchronous prepared model snapshot.

        A prepared constructor can carry the complete model signature it just
        computed through this local operation. Public calls and later
        executions still recompute it.
        This does not retain a signature across caller-visible mutation points.
        """
        atoms = tuple(Atom.from_value(a) for a in atoms)
        checked_integer(charge, "ionic charge", low=-(2**31), high=2**31 - 1)
        checked_integer(multiplicity, "multiplicity", low=1, high=2**31 - 1)
        if self._method == _native.METHOD_GFN2_XTB:
            intrinsic = {
                "name": "GFN2-xTB intrinsic minimal basis",
                "parameter_source": "xtbloom@5a67cc59ace94c8296e873503b2ae1298e7c2861",
                "element_domain": [1, 86],
            }
            return {
                "intrinsic_basis": intrinsic,
                "model_identity": canonical_hash(
                    {
                        "method": "gfn2-xtb",
                        "intrinsic_basis": intrinsic,
                        "atoms": [a.atomic_number for a in atoms],
                        "charge": int(charge),
                        "multiplicity": int(multiplicity),
                    }
                ),
            }
        result = {}
        for role, basis in (
            ("orbital", self._basis),
            ("auxiliary", self._auxiliary_basis),
        ):
            if basis is None:
                continue
            shells = self._shells_for_atoms(atoms, None if role == "orbital" else basis)
            mode = (
                basis.representation
                if isinstance(basis, BasisSet)
                else self._representation_name
            )
            result[role] = resolved_basis_metadata(
                basis,
                shells,
                atoms,
                representation=mode,
                charge=charge,
                multiplicity=multiplicity,
                role=role,
            )
        result["model_identity"] = canonical_hash(
            {
                "calculator": self._model_signature()
                if model_signature is None
                else model_signature,
                "basis": result,
                "charge": int(charge),
                "multiplicity": int(multiplicity),
            }
        )
        return result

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
            )
        )

    def _accuracy_assessment(
        self,
        atoms: typing.Any,
        charge: typing.Any,
        multiplicity: typing.Any,
        converged: typing.Any,
    ) -> typing.Any:
        """Attach a request without inventing operator audits or certificates."""
        if self._target_accuracy is None:
            return None
        return AccuracyAssessment(
            self.resolved_model(atoms, charge=charge, multiplicity=multiplicity),
            self._target_accuracy,
            converged=converged,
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
        if self._method == _native.METHOD_GFN2_XTB:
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

    def _preflight_hf_basis(
        self, atoms: typing.Any, *, compute_forces: typing.Any = True
    ) -> None:
        """Reject the complete missing basis closure before native preparation.

        Keep dispersion admission independent of the Gaussian operator report.
        Runtime shape/resource and occupation checks remain native.
        """
        if self._method == _native.METHOD_GFN2_XTB:
            return
        if self._dispersion_method_ir is not None:
            self._dispersion_method_ir.preflight_atomic_numbers(
                tuple(atom.atomic_number for atom in atoms)
            )
        report = self.basis_capability_report(atoms, compute_forces=compute_forces)
        if not report["eligible"]:
            raise NotImplementedError("; ".join(report["reasons"]))

    def _create_native_system(
        self,
        context: ctypes.c_void_p,
        atoms: Sequence[Atom],
        charge: int,
        multiplicity: int,
        basis: str | Sequence[Shell] | None = None,
    ) -> ctypes.c_void_p:
        if self._method == _native.METHOD_GFN2_XTB:
            if basis is not None:
                raise ValueError("GFN2-xTB does not accept a Gaussian basis")
            checked_integer(charge, "ionic charge", low=-(2**31), high=2**31 - 1)
            checked_integer(multiplicity, "multiplicity", low=1, high=2**31 - 1)
            checked_integer(len(atoms), "atom count", low=1, high=2**32 - 1)
            atom_array = (_native.AtomDescriptor * len(atoms))(
                *(
                    _native.AtomDescriptor(atom.atomic_number, *atom.position)
                    for atom in atoms
                )
            )
            descriptor = _native.SystemDescriptor(
                ctypes.sizeof(_native.SystemDescriptor),
                _native.ABI_VERSION,
                atom_array,
                len(atom_array),
                None,
                0,
                None,
                0,
                int(charge),
                int(multiplicity),
                _native.BASIS_CARTESIAN,
            )
            system = ctypes.c_void_p()
            _native.check(
                self._library,
                self._library.generativeqc_system_create(
                    context, ctypes.byref(descriptor), ctypes.byref(system)
                ),
                context=context,
            )
            return system
        selected_basis = self._basis_for_atoms(atoms, basis)
        checked_integer(charge, "ionic charge", low=-(2**31), high=2**31 - 1)
        checked_integer(multiplicity, "multiplicity", low=1, high=2**31 - 1)
        checked_integer(len(atoms), "atom count", low=1, high=2**32 - 1)
        from . import _basis_builtin

        if (
            basis is None
            and self._dispersion_method_ir is not None
            and self._dispersion_method_ir.basis is not None
            and hasattr(self._library, "generativeqc_system_create_named_ks_v1")
        ):
            from generativeqc_compiler.method.basis_binding import (
                validate_basis_snapshot,
            )

            from ._named_ks import create_named_system, select_named_program

            graph = self._dispersion_method_ir
            validate_basis_snapshot(graph.basis, selected_basis)
            name = select_named_program(
                self._library,
                graph,
                _native.BACKEND_CUDA
                if self._device_name == "cuda"
                else _native.BACKEND_CPU_REFERENCE,
            )
            if name is not None:
                return create_named_system(
                    self._library, context, atoms, charge, multiplicity, name, graph
                )

        auxiliary_consumer = (
            self._auxiliary_basis_consumer("df_metric") if basis is not None else None
        )
        auxiliary_role = (
            None
            if auxiliary_consumer is None
            else (
                _native.AUXILIARY_ROLE_SCF
                if auxiliary_consumer == "scf_df"
                or (
                    auxiliary_consumer == "full_df"
                    and self._method in (_native.METHOD_RHF, _native.METHOD_UHF)
                )
                else (
                    _native.AUXILIARY_ROLE_CORRELATION
                    if auxiliary_consumer in ("correlation_df", "full_df")
                    else _native.AUXILIARY_ROLE_KS
                )
            )
        )
        if _basis_builtin.is_catalog_record(selected_basis, library=self._library) and (
            auxiliary_role is None or _basis_builtin.has_auxiliary_create(self._library)
        ):
            return _basis_builtin.create_system(
                self._library,
                context,
                selected_basis,
                atoms,
                charge,
                multiplicity,
                auxiliary_role=auxiliary_role,
            )
        atom_array = (_native.AtomDescriptor * len(atoms))(
            *(
                _native.AtomDescriptor(atom.atomic_number, *atom.position)
                for atom in atoms
            )
        )
        template_symbol = (
            "generativeqc_system_create_basis_template_auxiliary_v1"
            if auxiliary_role is not None
            else "generativeqc_system_create_basis_template_v1"
        )
        template_create = getattr(self._library, template_symbol, None)
        use_template = isinstance(selected_basis, BasisSet)
        if use_template:
            if template_create is None:
                raise RuntimeError(f"selected native library lacks {template_symbol}")
            descriptor = _native.SystemDescriptor(
                struct_size=ctypes.sizeof(_native.SystemDescriptor),
                abi_version=_native.ABI_VERSION,
                atoms=atom_array,
                atom_count=len(atom_array),
                charge=int(charge),
                multiplicity=int(multiplicity),
                basis_representation=(
                    _native.BASIS_SPHERICAL
                    if selected_basis.representation == "spherical"
                    else _native.BASIS_CARTESIAN
                ),
            )
            system = ctypes.c_void_p()
            from ._basis_native import NativeBasisTemplate

            source = NativeBasisTemplate.from_basis(selected_basis, atoms)
            if (
                auxiliary_role is None
                and source.has_ecp
                and self._density_fitting_mode != _native.DENSITY_FITTING_NONE
                and not self._supports_fitted_ecp_basis()
                and self._method not in _CORRELATED_METHODS
            ):
                raise NotImplementedError(
                    "ECP density-fitting execution is not yet validated"
                )
            if auxiliary_role is not None:
                status = template_create(
                    context,
                    ctypes.byref(descriptor),
                    ctypes.byref(source.descriptor),
                    auxiliary_role,
                    ctypes.byref(system),
                )
            else:
                status = template_create(
                    context,
                    ctypes.byref(descriptor),
                    ctypes.byref(source.descriptor),
                    ctypes.byref(system),
                )
            _native.check(self._library, status, context=context)
            return system
        shells = self._shells_for_atoms(atoms, basis)
        checked_integer(len(shells), "shell count", low=1, high=2**32 - 1)
        checked_integer(
            sum(len(s.primitives) for s in shells),
            "primitive count",
            low=1,
            high=2**32 - 1,
        )
        flattened_primitives: list[Primitive] = []
        shell_descriptors: list[_native.ShellDescriptor] = []
        for shell in shells:
            offset = len(flattened_primitives)
            flattened_primitives.extend(shell.primitives)
            shell_descriptors.append(
                _native.ShellDescriptor(
                    shell.atom_index,
                    shell.angular_momentum,
                    offset,
                    len(shell.primitives),
                )
            )
        shell_array = (_native.ShellDescriptor * len(shell_descriptors))(
            *shell_descriptors
        )
        primitive_array = (_native.PrimitiveDescriptor * len(flattened_primitives))(
            *(
                _native.PrimitiveDescriptor(p.exponent, p.coefficient)
                for p in flattened_primitives
            )
        )
        descriptor = _native.SystemDescriptor(
            ctypes.sizeof(_native.SystemDescriptor),
            _native.ABI_VERSION,
            atom_array,
            len(atom_array),
            shell_array,
            len(shell_array),
            primitive_array,
            len(primitive_array),
            int(charge),
            int(multiplicity),
            (
                _native.BASIS_SPHERICAL
                if selected_basis.representation == "spherical"
                else _native.BASIS_CARTESIAN
            )
            if isinstance(selected_basis, BasisSet)
            else self._basis_representation,
        )
        system = ctypes.c_void_p()
        from .ecp import resolve_ecp

        cores, ecp_terms = resolve_ecp(selected_basis, atoms)
        if ecp_terms:
            if (
                self._density_fitting_mode != _native.DENSITY_FITTING_NONE
                and not self._supports_fitted_ecp_basis()
                and self._method not in _CORRELATED_METHODS
            ):
                raise NotImplementedError(
                    "ECP density-fitting execution is not yet validated"
                )
            core_array = (ctypes.c_int32 * len(cores))(*cores)
            term_array = (_native.EcpTermDescriptor * len(ecp_terms))(
                *(_native.EcpTermDescriptor(*t) for t in ecp_terms)
            )
            _native.check(
                self._library,
                self._library.generativeqc_system_create_ecp(
                    context,
                    ctypes.byref(descriptor),
                    core_array,
                    term_array,
                    len(term_array),
                    ctypes.byref(system),
                ),
            )
            return system
        create_system = self._library.generativeqc_system_create
        auxiliary_consumer = (
            self._auxiliary_basis_consumer("df_metric") if basis is not None else None
        )
        if auxiliary_consumer:
            create_system = getattr(
                self._library,
                "generativeqc_scf_auxiliary_system_create_v1"
                if auxiliary_consumer == "scf_df"
                or (
                    auxiliary_consumer == "full_df"
                    and self._method in (_native.METHOD_RHF, _native.METHOD_UHF)
                )
                else (
                    "generativeqc_correlation_auxiliary_system_create_v1"
                    if auxiliary_consumer in ("correlation_df", "full_df")
                    else "generativeqc_ks_auxiliary_system_create_v1"
                ),
                None,
            )
            if create_system is None:
                raise NotImplementedError(
                    "native library lacks the requested source-only DF auxiliary admission"
                )
        _native.check(
            self._library,
            create_system(context, ctypes.byref(descriptor), ctypes.byref(system)),
            context=context,
        )
        return system

    def _resource_request(
        self,
        systems: typing.Any,
        *,
        charges: typing.Any = None,
        multiplicities: typing.Any = None,
        ks_options: typing.Any = None,
        properties: typing.Any = None,
        _include_native_program: bool = False,
        _allow_native_dense_forces: bool = True,
    ) -> typing.Any:
        """Build capacity metadata, optionally carrying its native discovery result.

        CUDA preparation consumes the same local catalog selection for optional
        headroom, correction sizing and native preparation. This avoids repeated
        graph serialization without caching discovery across library lifetimes.
        """
        from .initial_guess import with_initial_guess_resources

        systems = tuple(tuple(system) for system in systems)
        request = self._base_resource_request(
            systems,
            charges=charges,
            multiplicities=multiplicities,
            ks_options=ks_options,
            properties=properties,
            _allow_native_dense_forces=_allow_native_dense_forces,
        )
        request = with_initial_guess_resources(
            request, self, systems, charges, multiplicities
        )
        native_program = None
        if _include_native_program:
            from ._named_ks import select_resource_program

            native_program = select_resource_program(self, request)
        if self._dispersion_method_ir is not None:
            from .resources_d4 import with_native_xc_capacity

            request = with_native_xc_capacity(
                request,
                self,
                ks_options,
                _native_ks=native_program is not None
                if _include_native_program
                else None,
            )
        return (request, native_program) if _include_native_program else request

    def _resource_dispersion_graph(self) -> typing.Any:
        """Use the identical catalog program for budgeted intrinsic CUDA PBE-D4."""
        if self._cuda_intrinsic_pbe_d4 or (
            self._device_name == "cpu" and self._method == _native.METHOD_PBE_D4_RKS
        ):
            # The intrinsic C ABI has a fixed D4 allowance. The named ABI
            # transports the caller's correction cap and global device ledger.
            return self.method_ir
        if self._dispersion_method_ir is not None:
            return self._dispersion_method_ir
        if self._cpu_r2scan3c_catalog_binding() is not None:
            return self.method_ir
        return None

    def _cpu_r2scan3c_catalog_binding(self) -> tuple[bytes, str] | None:
        """Authenticate the CPU Hcore 3c lease, including backend-following DF.

        The native CPU resolver gives Auto the same FP64 DF-J layout as explicit
        CPU fitting. Keep the original setting in the execution descriptor.
        """
        if (
            self._device_name != "cpu"
            or self._density_fitting_mode
            not in (
                _native.DENSITY_FITTING_NONE,
                _native.DENSITY_FITTING_CPU_REFERENCE,
                _native.DENSITY_FITTING_AUTO,
            )
            or self._precision_mode != _native.PRECISION_FP64
            or self._automatic_initial_guess
            or self._initial_guess is not None
        ):
            return None
        if self._density_fitting_mode == _native.DENSITY_FITTING_NONE and not hasattr(
            self._library,
            "generativeqc_batch_prepare_named_ks_with_direct_host_resources_v1",
        ):
            return None
        graph = self._dispersion_method_ir
        basis_binding = None if graph is None else graph.basis
        basis = self._basis
        if (
            graph is None
            or graph.identifier != "R2SCAN-3c"
            or basis_binding is None
            or not isinstance(basis, BasisSet)
            or basis.name != basis_binding.name
            or basis.identity != basis_binding.basis_identity
            or basis.provenance.checksum != basis_binding.source_sha256
            or basis.representation != basis_binding.representation
            or basis_binding.ecp_core_electrons
            or any(element.ecp_core_electrons for element in basis.elements)
            or (
                isinstance(self._auxiliary_basis, BasisSet)
                and any(
                    element.ecp_core_electrons
                    for element in self._auxiliary_basis.elements
                )
            )
        ):
            return None
        from ._named_ks import cpu_r2scan3c_host_program

        program = cpu_r2scan3c_host_program(self._library, graph)
        if program is None:
            return None
        return program, graph.manifest_identity

    def _ordinary_cpu_direct_context(self, *, allow_packed: bool = False) -> bool:
        """Match the base graph for Direct quotes independently of seed policy."""
        return (
            self._device_name == "cpu"
            and self._density_fitting_mode == _native.DENSITY_FITTING_NONE
            and self._precision_mode == _native.PRECISION_FP64
            and self._auxiliary_basis is None
            and (allow_packed or not self._cpu_packed_eri_maximum_bytes)
            and (
                not isinstance(self._basis, BasisSet)
                or not any(
                    element.ecp_core_electrons for element in self._basis.elements
                )
            )
        )

    def _direct_cpu_native_d3(self) -> bool:
        """Match qualified named Direct CPU KS D3 graphs without a compatibility peer."""
        from generativeqc_compiler.method import D3Spec, DispersionCorrectionPrimitive

        from ._named_ks import direct_cpu_d3_program

        graph = self._resource_dispersion_graph()
        if graph is None:
            return False
        corrections = tuple(
            node
            for node in graph.primitives
            if isinstance(node, DispersionCorrectionPrimitive)
        )
        return (
            self._ordinary_cpu_direct_context(allow_packed=True)
            and len(corrections) == 1
            and isinstance(corrections[0].specification, D3Spec)
            and direct_cpu_d3_program(self._library, graph) is not None
        )

    def _direct_cpu_native_d4(self) -> bool:
        """Match the complete correction graph and its seed-free admission scope."""
        from ._named_ks import _DIRECT_CPU_PACKED_D4_PROGRAMS, direct_cpu_d4_program

        if not (
            self._ordinary_cpu_direct_context(allow_packed=True)
            and self._initial_guess is None
        ):
            return False
        program = direct_cpu_d4_program(
            self._library, self._resource_dispersion_graph()
        )
        if program is None:
            return False
        if not self._cpu_packed_eri_maximum_bytes:
            return True
        return program in _DIRECT_CPU_PACKED_D4_PROGRAMS

    def _direct_cpu_sealed_energy_plan(self, options: typing.Any) -> bool:
        """Honor separate energy quotes for qualified native hybrid/D3/D4 models."""
        from ._named_ks import select_named_program

        if self._direct_cpu_native_d4() or self._direct_cpu_native_d3():
            return True
        # Match by canonical MethodIR identity through the native catalog so
        # user-composed MethodIR recipes and Libxc aliases inherit the same
        # energy-only resource quoting as built-in named hybrid selectors.
        return (
            self._ordinary_cpu_direct_context()
            and self._resource_dispersion_graph() is None
            and select_named_program(
                self._library, options.method_ir, _native.BACKEND_CPU_REFERENCE
            )
            in (
                b"libxc:pbe0",
                b"libxc-uks:pbe0",
                b"pbe0-rks",
                b"pbe0-uks",
                b"b3lyp-rks",
                b"b3lyp-uks",
            )
        )

    def _quote_cuda_direct_hf_fleet(
        self, systems: typing.Any, charges: typing.Any, multiplicities: typing.Any
    ) -> tuple[int, ...]:
        """Quote the same cold native HF topology without retaining a second fleet."""
        library = self._library
        query = library.generativeqc_resource_hf_cuda_prepared_quote_v1
        query.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_size_t,
        ]
        query.restype = ctypes.c_int
        count = len(systems)
        charges = (0,) * count if charges is None else charges
        multiplicities = (1,) * count if multiplicities is None else multiplicities
        context = ctypes.c_void_p()
        batch = ctypes.c_void_p()
        handles = []
        try:
            _native.check(
                library,
                library.generativeqc_context_create(
                    ctypes.byref(self._context_descriptor()), ctypes.byref(context)
                ),
            )
            for atoms, charge, multiplicity in zip(
                systems, charges, multiplicities, strict=True
            ):
                handles.append(
                    self._create_native_system(context, atoms, charge, multiplicity)
                )
            handle_array = (ctypes.c_void_p * count)(
                *(handle.value for handle in handles)
            )
            method = self._method_descriptor(systems=systems)
            _native.check(
                library,
                library.generativeqc_batch_prepare(
                    context,
                    handle_array,
                    count,
                    ctypes.cast(
                        ctypes.byref(method), ctypes.POINTER(_native.MethodDescriptor)
                    ),
                    _native.BATCH_ENABLE_WARM_STARTS,
                    ctypes.byref(batch),
                ),
                context=context,
            )
            output = (ctypes.c_uint64 * 7)()
            _native.check(library, query(batch, 1, output, len(output)))
            return tuple(output)
        finally:
            if batch.value:
                library.generativeqc_batch_destroy(batch)
            for handle in handles:
                library.generativeqc_system_destroy(handle)
            if context.value:
                library.generativeqc_context_destroy(context)

    def _base_resource_request(
        self,
        systems: typing.Any,
        *,
        charges: typing.Any = None,
        multiplicities: typing.Any = None,
        ks_options: typing.Any = None,
        properties: typing.Any = None,
        _allow_native_dense_forces: bool = True,
    ) -> typing.Any:
        """Resolve this calculator's active scientific controls without executing."""
        if self._capabilities.family == "density_functional":
            fitted = self._density_fitting_mode == _native.DENSITY_FITTING_CUDA
            cpu_fitted = self._device_name == "cpu" and self._density_fitting_mode in (
                _native.DENSITY_FITTING_CPU_REFERENCE,
                _native.DENSITY_FITTING_AUTO,
            )
            cpu_composite_binding = self._cpu_r2scan3c_catalog_binding()
            direct_cpu_3c = cpu_composite_binding is not None and not cpu_fitted
            if self._density_fitting_mode != _native.DENSITY_FITTING_NONE and not (
                fitted or cpu_fitted
            ):
                raise NotImplementedError(
                    "unqualified KS density-fitting resource plans"
                )
            correction_graph = self._resource_dispersion_graph()
            fitted_ks_huckel = (
                cpu_fitted
                and cpu_composite_binding is None
                and self._initial_guess is not None
                and self._initial_guess.kind == "huckel"
                and self._ks_options is not None
                and self._ks_options.method_ir.spin == "unpolarized"
            )
            if cpu_fitted and (
                (self._initial_guess is not None and not fitted_ks_huckel)
                or (correction_graph is not None and cpu_composite_binding is None)
            ):
                raise NotImplementedError(
                    "CPU DF KS host resource plans require Hcore or restricted Huckel and exclude unsupported corrections"
                )
            from ._cpu_force_resources import qualified_direct_semilocal_context
            from ._named_ks import has_d4_correction, select_named_program
            from .ks import (
                composite_stationary_second_order_eligible,
                electronic_method_ir,
                find_host_range_point,
                resolve_ks_options,
            )
            from .resources_ks import ks_resource_request

            requested = self._resource_properties(properties)
            options = self._ks_options if ks_options is None else ks_options
            method = self._method_name
            if self._cuda_intrinsic_pbe_d4 or (
                self._device_name == "cpu" and self._method == _native.METHOD_PBE_D4_RKS
            ):
                if self._cuda_intrinsic_pbe_d4 and "forces" in requested:
                    raise NotImplementedError(
                        "budgeted CUDA pbe-d4-rks supports energy and second derivatives, not forces"
                    )
                method = "pbe-rks"
                options = resolve_ks_options(
                    method,
                    replace(
                        options,
                        functional=None,
                        composition=electronic_method_ir(options.method_ir),
                    ),
                )
            named_cuda_correction = self._device_name == "cuda" and (
                self._cuda_named_correction
                or has_d4_correction(self._resource_dispersion_graph())
            )
            cuda_output_aware = (
                named_cuda_correction
                or (
                    self._device_name == "cuda"
                    and find_host_range_point(options.execution_plan) is not None
                )
                or self._cuda_split_hybrid_stationary is not None
                or self._cuda_direct_hybrid_energy_plan
                or self._cuda_pbe_range_stationary
                or (
                    properties is not None
                    and requested == {"energy"}
                    and self._device_name == "cuda"
                    and self._method
                    in (
                        _native.METHOD_LDA_RKS,
                        _native.METHOD_LDA_UKS,
                        _native.METHOD_PBE_RKS,
                        _native.METHOD_PBE_UKS,
                        _native.METHOD_R2SCAN_RKS,
                        _native.METHOD_R2SCAN_UKS,
                    )
                    and self._density_fitting_mode == _native.DENSITY_FITTING_NONE
                    and self._precision_mode == _native.PRECISION_FP64
                    and self._initial_guess is None
                    and options.xc_schedule == "device_fused"
                    and hasattr(
                        self._library,
                        "generativeqc_internal_ks_batch_prepare_with_host_device_v1",
                    )
                )
            )
            output_aware = (
                self._cpu_packed_eri_maximum_bytes
                or qualified_direct_semilocal_context(self)
                or (
                    properties is not None
                    and requested == {"energy"}
                    and self._direct_cpu_sealed_energy_plan(options)
                )
                or cpu_fitted
                or direct_cpu_3c
                or (
                    self._device_name == "cuda"
                    and (
                        fitted
                        or cuda_output_aware
                        or composite_stationary_second_order_eligible(options.method_ir)
                    )
                )
            )
            planned = (
                requested
                if output_aware
                else self._capabilities.supported_properties | requested
            )
            correction = self._resource_dispersion_graph()
            native_dense_correction = _allow_native_dense_forces and (
                correction is None
                or (
                    self._device_name == "cpu"
                    and "forces" in planned
                    and hasattr(
                        self._library,
                        "generativeqc_ks_d4_resource_query_v1"
                        if has_d4_correction(correction)
                        else "generativeqc_ks_d3_resource_query_v1",
                    )
                    and select_named_program(
                        self._library, correction, _native.BACKEND_CPU_REFERENCE
                    )
                    is not None
                )
            )
            return ks_resource_request(
                systems,
                charges=charges,
                multiplicities=multiplicities,
                method=method,
                basis=self._basis,
                backend=self._device_name,
                precision={
                    _native.PRECISION_FP64: "fp64",
                    _native.PRECISION_AUTO: "auto",
                }[self._precision_mode],
                basis_representation=self._representation_name,
                diis_history=self._diis_history,
                max_iterations=self._max_iterations,
                energy_tolerance=self._energy_tolerance,
                density_tolerance=self._density_tolerance,
                screening_tolerance=self._screening_tolerance,
                ks_options=options,
                device_id=self._device_id,
                library=self._library,
                include_forces="forces" in planned,
                cpu_packed_eri_maximum_bytes=self._cpu_packed_eri_maximum_bytes,
                _allow_native_dense_forces=native_dense_correction,
                _cuda_energy_only=cuda_output_aware and "forces" not in planned,
                _fitted=(
                    (
                        self._auxiliary_basis,
                        self._density_fitting_memory_budget_bytes,
                        self._density_fitting_relative_threshold,
                    )
                    if fitted or cpu_fitted
                    else None
                ),
                _cpu_df_catalog_program=cpu_composite_binding if cpu_fitted else None,
                _cpu_direct_3c_catalog_program=cpu_composite_binding
                if direct_cpu_3c
                else None,
                _cpu_df_explicit=(
                    self._density_fitting_mode == _native.DENSITY_FITTING_CPU_REFERENCE
                ),
                _application_precision_budget=getattr(
                    self, "_application_precision_budget", None
                ),
            )
        if self._method in {_native.METHOD_MP2, _native.METHOD_UMP2}:
            raise NotImplementedError(
                "resource planning is not implemented for canonical MP2"
            )
        if self._method not in _HF_METHODS:
            raise NotImplementedError(
                "resource estimation currently supports Hartree-Fock methods only"
            )
        from .resources_hf import hf_resource_request

        request = hf_resource_request(
            systems,
            charges=charges,
            multiplicities=multiplicities,
            method=_method_manifest.METHOD_ID_TO_NAME[self._method],
            basis=self._basis,
            auxiliary_basis=self._auxiliary_basis,
            backend=self._device_name,
            basis_representation=self._representation_name,
            density_fitting={
                _native.DENSITY_FITTING_NONE: "none",
                _native.DENSITY_FITTING_CPU_REFERENCE: "cpu",
                _native.DENSITY_FITTING_CUDA: "cuda",
                _native.DENSITY_FITTING_AUTO: "auto",
            }[self._density_fitting_mode],
            diis_history=self._diis_history,
            max_iterations=self._max_iterations,
            energy_tolerance=self._energy_tolerance,
            density_tolerance=self._density_tolerance,
            screening_tolerance=self._screening_tolerance,
            precision={
                _native.PRECISION_FP64: "fp64",
                _native.PRECISION_AUTO: "auto",
            }[self._precision_mode],
            density_fitting_relative_threshold=self._density_fitting_relative_threshold,
            density_fitting_memory_budget_bytes=self._density_fitting_memory_budget_bytes,
            device_id=self._device_id,
            library=self._library,
            _prepared_cuda_quote=(
                lambda: self._quote_cuda_direct_hf_fleet(
                    systems, charges, multiplicities
                )
            )
            if self._device_name == "cuda"
            and self._density_fitting_mode == _native.DENSITY_FITTING_NONE
            and hasattr(
                self._library, "generativeqc_resource_hf_cuda_prepared_quote_v1"
            )
            else None,
        )
        if request.identity.backend == "cpu":
            query = getattr(
                self._library, "generativeqc_cpu_resource_inventory_version_v1", None
            )
            if query is not None:
                query.argtypes = []
                query.restype = ctypes.c_int
            if query is None or query() != 1:
                return replace(
                    request,
                    unsupported_reason="native library does not implement CPU allocation inventory v1",
                )
        return request

    def _dispersion_resource_request(
        self,
        systems: typing.Any,
        electronic_request: typing.Any,
        *,
        _native_ks: bool | None = None,
        _native_ks_required: bool = False,
    ) -> typing.Any:
        """Present the native correction inventory for an admitted global plan."""
        graph = self._resource_dispersion_graph()
        if graph is None:
            return None

        from generativeqc_compiler.method import (
            D3Spec,
            D4Spec,
            DispersionCorrectionPrimitive,
            GeometricCounterpoisePrimitive,
        )

        corrections = tuple(
            node
            for node in graph.primitives
            if isinstance(node, DispersionCorrectionPrimitive)
        )
        has_gcp = any(
            isinstance(node, GeometricCounterpoisePrimitive)
            for node in graph.primitives
        )
        from ._named_ks import cuda_r2scan3c_resource_graph, select_resource_program

        cpu_composite_binding = self._cpu_r2scan3c_catalog_binding()
        cpu_composite = self._device_name == "cpu" and cpu_composite_binding is not None

        if (
            len(corrections) != 1
            or not isinstance(corrections[0].specification, (D3Spec, D4Spec))
            or (
                has_gcp
                and not (
                    cuda_r2scan3c_resource_graph(graph, self._device_name)
                    or cpu_composite
                )
            )
        ):
            raise NotImplementedError(
                "global ResourcePlan supports individual D3/D4 or qualified native r2SCAN-3c corrections"
            )

        native_ks = (
            select_resource_program(self, electronic_request) is not None
            if _native_ks is None
            else _native_ks
        )
        if _native_ks_required and not native_ks:
            raise NotImplementedError(
                "CUDA Hessian requires dispersion capacity owned by the native KS batch"
            )
        if isinstance(corrections[0].specification, D4Spec):
            if not native_ks:
                raise NotImplementedError(
                    "global D4 ResourcePlan requires native KS correction capacity and qualified electronic ownership"
                )
            from .resources_d4 import d4_resource_request
            from .resources_ks import native_dense_force_request

            request = d4_resource_request
            correction_controls = {
                "_cpu_native_only": (
                    self._direct_cpu_native_d4() or (cpu_composite and native_ks)
                )
                and (
                    electronic_request.identity.observables == ("energy",)
                    or native_dense_force_request(electronic_request)
                    or cpu_composite
                    or bool(self._cpu_packed_eri_maximum_bytes)
                )
            }
        else:
            from .resources_d3 import d3_resource_request
            from .resources_ks import native_dense_force_request

            request = d3_resource_request
            correction_controls = {
                "_cpu_native_only": (
                    native_ks
                    and self._direct_cpu_native_d3()
                    and (
                        electronic_request.identity.observables == ("energy",)
                        or native_dense_force_request(electronic_request)
                        or bool(self._cpu_packed_eri_maximum_bytes)
                    )
                )
            }
        return request(
            tuple(tuple(atom.atomic_number for atom in system) for system in systems),
            method=graph,
            backend=self._device_name,
            device_id=self._device_id,
            maximum_bytes=self._dispersion_memory_budget_bytes,
            library=self._library,
            _native_ks=native_ks,
            **correction_controls,
        )

    def _effective_ks_selection(
        self,
        systems: typing.Any,
        *,
        charges: typing.Any = None,
        multiplicities: typing.Any = None,
    ) -> typing.Any:
        """Resolve an exact DFT profile without overriding resource promises.

        Explicit budgets retain the user's bounded native schedule: a profile
        was qualified under its own capacity and cannot enlarge that promise.
        """

        from .ks import ProfiledKsSelection

        if (
            self._ks_options is None
            or self._device_name != "cuda"
            or self._precision_mode != _native.PRECISION_FP64
            or self._resource_budget is not None
            or self._density_fitting_mode != _native.DENSITY_FITTING_NONE
            or not self._automatic_initial_guess
        ):
            return ProfiledKsSelection(self._ks_options)
        count = len(systems)
        charges = tuple(0 for _ in range(count)) if charges is None else tuple(charges)
        multiplicities = (
            tuple(1 for _ in range(count))
            if multiplicities is None
            else tuple(multiplicities)
        )
        if len(charges) != count or len(multiplicities) != count:
            raise ValueError("charges and multiplicities must match the batch size")
        from .ks import native_ks_options, profiled_ks_selection
        from .profiles import dft_selection_context

        selection = profiled_ks_selection(
            self._ks_options,
            self.profile_diagnostics,
            systems,
            charges=charges,
            multiplicities=multiplicities,
            selection_context=dft_selection_context(
                basis=self._basis,
                representation="spherical"
                if self._basis_representation == _native.BASIS_SPHERICAL
                else "cartesian",
                batch=count,
                method_identity=self._ks_options.method_ir.identity,
                controls=(
                    self._max_iterations,
                    self._diis_history,
                    self._energy_tolerance,
                    self._density_tolerance,
                    self._screening_tolerance,
                ),
            ),
        )
        if selection.options is not None:
            if self._ks_options_version != 1:
                raise NotImplementedError(
                    "native library does not support the current semantic KS execution-plan ABI"
                )
            native_ks_options(
                selection.options, library=self._library, backend=self._backend
            )
        return selection

    def _effective_ks_options(
        self,
        systems: typing.Any,
        *,
        charges: typing.Any = None,
        multiplicities: typing.Any = None,
    ) -> typing.Any:
        """Resolve an exact local DFT09 schedule for this batch without mutation."""

        return self._effective_ks_selection(
            systems,
            charges=charges,
            multiplicities=multiplicities,
        ).options

    def estimate_resources(
        self,
        systems: typing.Any,
        *,
        charges: typing.Any = None,
        multiplicities: typing.Any = None,
        budget: typing.Any = None,
        properties: Iterable[str] | None = None,
    ) -> typing.Any:
        """Dry-run the active scientific inputs; no solve or warm-state mutation.

        Optional direct all-electron CPU semilocal forces reserve their workspace
        only when explicitly requested in ``properties``. Ordinary native Direct
        CPU PBE0/B3LYP and qualified named CUDA corrections and hybrids can plan
        explicit energy separately; those energy-only batches cannot replay forces.
        """
        from generativeqc_compiler.common.resources import ResourceBudget

        from .resources_planning import plan_resources

        systems = tuple(
            tuple(Atom.from_value(atom) for atom in system) for system in systems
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
        budget = self._resource_budget if budget is None else budget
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
        systems: Sequence[Iterable[Atom | tuple[str | int, Sequence[float]]]],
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
    ) -> typing.Any:
        """Execute a one-shot native ragged batch and return per-system status.

        Systems are ragged Bohr-coordinate atom sequences. Energies use Hartree;
        force arrays use Hartree/Bohr. ``strict=False`` returns failed item
        statuses alongside successes; ``strict=True`` raises on any item failure.
        The temporary prepared plan closes before return, while result arrays
        remain valid. Whole-call preparation/native errors always propagate.
        See :ref:`python-batch-values` and :ref:`python-batch-errors`."""

        with self.prepare_batch(
            systems,
            charges=charges,
            multiplicities=multiplicities,
            warm_start=False,
        ) as batch:
            return batch.execute(strict=strict)

    def _checked_rks_second_order_atoms(
        self,
        atoms: Iterable[Atom | tuple[str | int, Sequence[float]]],
        *,
        multiplicity: int,
        endpoint: str,
    ) -> tuple[Atom, ...]:
        if (
            self._ks_options is not None
            and self._ks_options.has_separate_nonlocal_grid
            and not self._cuda_rks_second_order
        ):
            raise NotImplementedError(
                "independent XC/VV10 Hessians and HVPs require native CUDA"
            )
        if endpoint not in self._capabilities.supported_second_order:
            if self._cuda_hessian_package_error is not None:
                raise NotImplementedError(self._cuda_hessian_package_error)
            graph = self.method_ir
            method = self._method_name if graph is None else graph.identifier
            raise NotImplementedError(
                f"method {method!r} does not expose public {endpoint}; "
                "qualified domains are CPU Direct all-electron FP64 LDA/PBE RKS "
                "and linked UKS, including exact linked PBE-D3(BJ), ATM off "
                "(spherical requires a linked owner); CPU Direct all-electron FP64 "
                "Cartesian/spherical PBE0 RKS or B3LYP RKS/UKS compositions with "
                "full-range exchange in (0, 1], optionally with uncut two-body "
                "D3(BJ); exact linked CPU PBE0 UKS with the same bounds; "
                "canonical linked CPU B3LYP RKS/UKS also admits scalar "
                "ECPs; CUDA FP64 LDA/PBE/PBE0/B3LYP RKS/UKS with direct "
                "or cutoff-separated CUDA DF integrals, with or without scalar ECP; "
                "CUDA FP64 variational r2SCAN, r2SCAN-3c, r2SCAN+rVV10 "
                "and qualified catalog D3/D4; opt-in CUDA FP64 "
                "PBE plus explicit range-separated HF; "
                "variational M06-2X or MN15 RKS/UKS with orbital shells through f; "
                "or canonical FP64 WB97M-V RKS/UKS with "
                "CPU/CUDA, Cartesian/spherical, admitted DF and scalar ECPs"
            )
        if multiplicity != 1 and not (
            (
                self._composite_rks_second_order
                or self._cuda_rks_second_order
                or self._native_cpu_second_order
            )
            and self._ks_options.method_ir.spin == "polarized"
        ):
            raise NotImplementedError(
                "RKS requires multiplicity=1; open-shell second order requires "
                "an admitted polarized graph"
            )
        native_atoms = tuple(Atom.from_value(atom) for atom in atoms)
        if not native_atoms:
            raise ValueError("at least one atom is required")
        if self._cuda_split_hybrid_stationary is not None:
            # The molecular qualification covers spherical polarization; the
            # native endpoint separately admits the linked derivative leaves.
            basis_limits = [(None, 3, "orbital", "f")]
            if self._density_fitting_mode == _native.DENSITY_FITTING_CUDA:
                basis_limits.append((self._auxiliary_basis, 4, "auxiliary", "g"))
            for basis, limit, role, label in basis_limits:
                selected = self._basis_for_atoms(native_atoms, basis)
                spherical = (
                    selected.representation == "spherical"
                    if isinstance(selected, BasisSet)
                    else self._basis_representation == _native.BASIS_SPHERICAL
                )
                if any(
                    shell.angular_momentum > (limit if spherical else 1)
                    for shell in self._shells_for_atoms(native_atoms, basis)
                ):
                    raise NotImplementedError(
                        f"CUDA split-hybrid Hessian/HVP requires {role} shells "
                        f"through {label} "
                        "(spherical for d and higher)"
                    )
        return native_atoms

    def _run_public_rks_second_order(
        self,
        atoms: tuple[Atom, ...],
        *,
        charge: int,
        multiplicity: int,
        operation: typing.Callable[[typing.Any], typing.Any],
        cache: typing.Any = ".artifacts",
        output_budget_bytes: int | None = None,
        grid_budget_bytes: int = 128 << 20,
        max_nonlocal_pairs: int = 16_777_216,
    ) -> typing.Any:
        import time
        from types import MappingProxyType

        from generativeqc_compiler.dft import NativeAO

        from .composite_rks_hessian import CompositeRKSResponse

        if not self._composite_rks_second_order or self._device_name == "cuda":
            raise NotImplementedError(
                "public second-order execution requires a linked native CPU/CUDA owner "
                "or an admitted CPU composite second-order model"
            )
        started = time.perf_counter()
        if type(grid_budget_bytes) is not int or grid_budget_bytes < 1:
            raise ValueError("grid_budget_bytes must be a positive integer")
        if type(max_nonlocal_pairs) is not int or max_nonlocal_pairs < 1:
            raise ValueError("max_nonlocal_pairs must be a positive integer")
        factory = CompositeRKSResponse.from_native
        options = {
            "grid_budget_bytes": grid_budget_bytes,
            "max_nonlocal_pairs": max_nonlocal_pairs,
        }

        with self.prepare_batch(
            [atoms],
            charges=[charge],
            multiplicities=[multiplicity],
            warm_start=False,
        ) as batch:
            primal = batch.execute(strict=True, properties=("energy",)).items[0]
            with (
                NativeAO(
                    atoms,
                    basis=self._basis,
                    representation=self._representation_name,
                    charge=charge,
                    multiplicity=multiplicity,
                ) as basis,
                factory(batch, basis, **options) as operator,
            ):
                result = operation(operator)
                result = replace(
                    result,
                    _diagnostics=MappingProxyType(
                        {
                            **result.diagnostics,
                            "geometry_identity": operator.state.identity.geometry_identity,
                            "electronic_method_identity": self._ks_options.method_ir.identity,
                            "total_method_identity": self.method_ir.identity,
                            "total_method_manifest_identity": self.method_ir.manifest_identity,
                            "scf_density_sha256": hashlib.sha256(
                                np.asarray(operator.state.density, dtype="<f8").tobytes(
                                    order="C"
                                )
                            ).hexdigest(),
                            "scf_density_shape": tuple(operator.state.density.shape),
                            "scf_occupied_orbitals": tuple(
                                int(np.count_nonzero(occupations))
                                for occupations in operator.state.occupations
                            ),
                            "scf_physical_residual": operator.state.physical_residual,
                            "scf_basis_identity": operator.state.identity.basis_identity,
                            "scf_grid_identity": operator.state.identity.grid_identity,
                            "scf_grid_sha256": _scf_grid_fingerprint(
                                operator.state.grid
                            ),
                            "scf_grid_point_count": len(operator.state.grid.points),
                        }
                    ),
                )
        del operator, basis, batch
        primal_diagnostics = {
            "scf_energy": primal.energy
            - (0 if primal.dispersion is None else primal.dispersion.energy),
            "total_energy": primal.energy,
            "dispersion_energy": 0
            if primal.dispersion is None
            else primal.dispersion.energy,
            "scf_iterations": primal.iterations,
            "scf_fock_builds": primal.fock_builds,
            "scf_executed_backend": primal.executed_backend,
        }
        del primal
        if self._d3_second_order_spec is not None:
            from .d3_hessian import compose_second_order

            result = compose_second_order(
                result,
                self._dispersion_method_ir,
                atoms,
                cache=cache,
                max_workspace_bytes=self._dispersion_memory_budget_bytes,
                output_budget_bytes=output_budget_bytes,
            )
        if self._composite_rks_second_order:
            result = replace(
                result,
                _diagnostics=MappingProxyType(
                    {
                        **result.diagnostics,
                        "public_calculator_endpoint": True,
                        **primal_diagnostics,
                        "endpoint_seconds": time.perf_counter() - started,
                    }
                ),
            )
        return result

    def hessian_vector_product(
        self,
        atoms: Iterable[Atom | tuple[str | int, Sequence[float]]],
        direction: typing.Any,
        *,
        charge: int = 0,
        multiplicity: int = 1,
        cache: typing.Any = ".artifacts",
        integral_budget_bytes: int = 64 << 20,
        solver_options: typing.Any = None,
        grid_budget_bytes: int = 128 << 20,
        max_nonlocal_pairs: int = 16_777_216,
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
        response subreservation (defaults 512 and 128 MiB). They do not bound
        process RSS or relax any scientific or work gate.

        ``direction`` must be finite real with shape ``(natoms, 3)``.
        Return a detached response record whose ``value`` has that shape;
        the Cartesian Hessian uses Hartree/Bohr squared. Invalid directions,
        failed response solves and exceeded budgets raise before publication.
        See :ref:`python-calculation-values` and :ref:`python-calculation-errors`."""
        from ._native_hessian import checked_direction

        native_atoms = self._checked_rks_second_order_atoms(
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
                grid_budget_bytes=grid_budget_bytes,
                solver_options=solver_options,
            )
        if self._cuda_rks_second_order:
            from ._native_hessian import run_native_cuda

            return run_native_cuda(
                self,
                native_atoms,
                charge=charge,
                multiplicity=multiplicity,
                direction=vector,
                integral_budget_bytes=integral_budget_bytes,
                grid_budget_bytes=grid_budget_bytes,
                max_nonlocal_pairs=max_nonlocal_pairs,
                solver_options=solver_options,
            )
        if self._composite_rks_second_order:
            from .composite_rks_hessian import composite_rks_hvp

            return self._run_public_rks_second_order(
                native_atoms,
                charge=charge,
                multiplicity=multiplicity,
                cache=cache,
                grid_budget_bytes=grid_budget_bytes,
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
        grid_budget_bytes: int = 128 << 20,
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
        native_atoms = self._checked_rks_second_order_atoms(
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
            grid_budget_bytes=grid_budget_bytes,
            solver_options=solver_options,
            max_eri_primitives=max_eri_primitives,
            max_map_terms=max_map_terms,
            numeric_budget_bytes=numeric_budget_bytes,
            response_budget_bytes=response_budget_bytes,
        )

    def hessian(
        self,
        atoms: Iterable[Atom | tuple[str | int, Sequence[float]]],
        *,
        charge: int = 0,
        multiplicity: int = 1,
        block_size: int | None = None,
        cache: typing.Any = ".artifacts",
        strategy: str | None = None,
        output_budget_bytes: int = 64 << 20,
        integral_budget_bytes: int = 64 << 20,
        solver_options: typing.Any = None,
        grid_budget_bytes: int = 128 << 20,
        max_nonlocal_pairs: int = 16_777_216,
        max_eri_primitives: int | None = None,
        max_map_terms: int | None = None,
        numeric_budget_bytes: int | None = None,
        response_budget_bytes: int | None = None,
        response_cache_precision: str = "fp64",
    ) -> typing.Any:
        """Assemble a bounded raw analytic semilocal or hybrid Cartesian Hessian.

        The matrix is never post-hoc symmetrized. The output budget must hold
        both the dense matrix and immutable publication; integral/response
        resources retain their independently checked contracts.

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
        response subreservation (defaults 512 and 128 MiB). Additional space
        can admit reusable coordinate sources without changing work limits.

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
        native_atoms = self._checked_rks_second_order_atoms(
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
                grid_budget_bytes=grid_budget_bytes,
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
                grid_budget_bytes=grid_budget_bytes,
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
                grid_budget_bytes=grid_budget_bytes,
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

        This explicit CPU FP64 all-electron workflow certifies unscreened J/K
        with SCF screening at most 1e-12. It reuses
        native SCF, J/K, SCF-domain XC and the shared coupled response action.
        ``SpinRootPolicy`` bounds the full spectrum/restarts and failure gates.
        ``previous`` is a completed ``SpinRootResult`` for the same model; its
        occupied spaces are projected as a seed and the new root is independently
        requalified. Root switches reject unless the policy explicitly allows
        them. Stable states pass through; unstable states need a lower, stationary,
        fully stable restart. Failure publishes no energy or force result.

        Coordinates are Bohr, energies Hartree and analytic forces Hartree/Bohr.
        UHF, native UMP2 UHF references and qualified semilocal polarized LDA/PBE
        are admitted; CUDA, fitting,
        ECP, mixed precision, complex/spin-flip stability and unqualified XC fail
        closed. Install ``generativeqc[stability]`` for the bounded CPU linear
        algebra. This is not a global-minimum or arbitrary spatial-symmetry proof.
        """
        from ._spin_root_workflow import stable_singlepoint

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

    def singlepoint(
        self,
        atoms: Iterable[Atom | tuple[str | int, Sequence[float]]],
        *,
        charge: int = 0,
        multiplicity: int = 1,
        properties: Iterable[str] | None = None,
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
        owner = self._singlepoint_context
        with owner.lock if owner is not None else nullcontext():
            return self._singlepoint(
                atoms, charge=charge, multiplicity=multiplicity, properties=properties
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

    def _singlepoint(
        self,
        atoms: Iterable[Atom | tuple[str | int, Sequence[float]]],
        *,
        charge: int = 0,
        multiplicity: int = 1,
        properties: Iterable[str] | None = None,
        component_methods: tuple[str, ...] = (),
        component_outputs: dict[str, Result] | None = None,
    ) -> Result:
        """Execute under the retained context's transaction lock, when present."""
        intent = getattr(self, "_provider_initialization_intent", None)
        if intent is not None:
            from ._provider_initialization_lifetime import require_no_pending_owner

            require_no_pending_owner()
        default_properties = properties is None
        if default_properties:
            properties = self._default_properties()
        if isinstance(properties, (str, bytes)):
            raise TypeError("properties must be an iterable of property names")
        try:
            requested_properties = frozenset(properties)
        except TypeError as error:
            raise TypeError(
                "properties must contain hashable property names"
            ) from error
        supported_properties = self._capabilities.supported_properties
        if not requested_properties or "energy" not in requested_properties:
            raise ValueError("properties must include 'energy'")
        from ._electronic_properties import PROPERTY_NAMES, DensityCapture

        electronic_properties = requested_properties & PROPERTY_NAMES
        unknown_properties = (
            requested_properties - {"energy", "forces"} - PROPERTY_NAMES
        )
        if unknown_properties:
            raise ValueError(
                self._unsupported_properties_message(
                    repr(name) for name in unknown_properties
                )
            )
        unsupported_properties = (
            requested_properties - supported_properties - PROPERTY_NAMES
        )
        # DFT forces are admitted by the prepared context after the actual
        # basis, operators and linked derivative providers are known.
        if unsupported_properties and not (
            unsupported_properties == {"forces"}
            and self._capabilities.family == "density_functional"
        ):
            raise ValueError(
                self._unsupported_properties_message(unsupported_properties)
            )
        compute_forces = "forces" in requested_properties
        native_atoms = tuple(Atom.from_value(atom) for atom in atoms)
        if not native_atoms:
            raise ValueError("at least one atom is required")
        density_capture = (
            DensityCapture(
                self, native_atoms, charge, multiplicity, requested_properties
            )
            if electronic_properties
            else None
        )
        self._preflight_hf_basis(native_atoms, compute_forces=compute_forces)
        resource_plan = None
        # A CPU KS singlepoint already uses PreparedBatch. Pass the requested
        # outputs to that owner instead of revalidating its own plan as external.
        batch_admits_cpu_ks = (
            self._resource_budget is not None
            and self._device_name == "cpu"
            and self._capabilities.family == "density_functional"
            and (
                self._dispersion_method_ir is None
                or compute_forces
                or self._direct_cpu_native_d4()
                or self._direct_cpu_native_d3()
                or self._density_fitting_mode
                in (
                    _native.DENSITY_FITTING_CPU_REFERENCE,
                    _native.DENSITY_FITTING_AUTO,
                )
                or self._cpu_r2scan3c_catalog_binding() is not None
            )
            and requested_properties <= {"energy", "forces"}
        )
        if (
            not batch_admits_cpu_ks
            and self._resource_budget is not None
            and (
                self._dispersion_method_ir is None
                or (self._device_name == "cpu" and compute_forces)
            )
        ):
            resource_plan = self.estimate_resources(
                [native_atoms],
                charges=[charge],
                multiplicities=[multiplicity],
                properties=requested_properties,
            ).require_feasible()
        if self._dispersion_method_ir is not None or (
            self._capabilities.family == "density_functional"
        ):
            # For ordinary CPU KS and CPU force requests, the owner plans the
            # electronic and any correction work together for the requested outputs.
            # Reuse the prepared-batch owner because the stationary snapshot ABI
            # is intentionally tied to a live native owner.  This avoids a second
            # scientific implementation in the single-system path. Energy-only
            # uses the same SCF owner and physical convergence gates. An explicit
            # energy-only request does not promise a canonical derivative export.
            with self.prepare_batch(
                [native_atoms],
                charges=[charge],
                multiplicities=[multiplicity],
                warm_start=False,
                ks_export=not (
                    not default_properties
                    and requested_properties == {"energy"}
                    and self._device_name == "cpu"
                    and self._capabilities.family == "density_functional"
                ),
                resource_plan=resource_plan,
                _resource_properties=requested_properties
                if batch_admits_cpu_ks
                else None,
            ) as batch:
                execution_properties = requested_properties - PROPERTY_NAMES
                if (
                    default_properties
                    and self._capabilities.family == "density_functional"
                ):
                    execution_properties = self._default_properties(
                        native_forces=batch._native_dft_force_eligible()
                    )
                item = batch.execute(
                    strict=True, properties=execution_properties
                ).items[0]
                electronic_outputs = (
                    density_capture.from_batch(batch)
                    if density_capture is not None
                    else {}
                )
                return Result(
                    energy=item.energy,
                    forces=item.forces,
                    converged=item.converged,
                    iterations=item.iterations,
                    energy_change=item.energy_change,
                    density_rms=item.density_rms,
                    executed_backend=item.executed_backend,
                    basis_metadata=item.basis_metadata,
                    accuracy=item.accuracy,
                    resource_diagnostics=batch.resource_diagnostics,
                    precision=item.precision,
                    physical_residual_rms=item.physical_residual_rms,
                    ks_diagnostic=item.ks_diagnostic,
                    exchange_provider=item.exchange_provider,
                    initial_guess=item.initial_guess,
                    ks_transport_diagnostic=batch.ks_transport_diagnostics[0],
                    dispersion=item.dispersion,
                    **electronic_outputs,
                )
        effective_ks_options = self._effective_ks_options(
            (native_atoms,),
            charges=(charge,),
            multiplicities=(multiplicity,),
        )
        if getattr(self, "_provider_initialization_intent", None) is not None and (
            multiplicity != 1 or resource_plan is not None
        ):
            raise NotImplementedError(
                "provider intent does not admit unrestricted or ledger execution"
            )
        provider_transaction = None
        if intent is not None:
            from ._provider_initialization_lifetime import begin

            provider_transaction = begin(self._library, self._singlepoint_context)
            context = provider_transaction.context
        elif self._singlepoint_context is not None:
            context = self._singlepoint_context.get(self._context_descriptor())
        else:
            context = ctypes.c_void_p()
            _native.check(
                self._library,
                self._library.generativeqc_context_create(
                    ctypes.byref(self._context_descriptor()), ctypes.byref(context)
                ),
            )
        system = ctypes.c_void_p()
        auxiliary_system = ctypes.c_void_p()
        calculation = ctypes.c_void_p()
        ledger = None
        resource_prepare = None
        resource_diagnostics = None
        primary_error: BaseException | None = None
        if provider_transaction is not None:
            provider_transaction.calculation = calculation
        try:
            if provider_transaction is not None:
                context = provider_transaction.open_context(self._context_descriptor())
            if (
                resource_plan is not None
                and resource_plan.requests[0].identity.backend == "cuda"
            ):
                from .resources_native import NativeDeviceLedger

                ledger = NativeDeviceLedger(
                    self._library,
                    resource_plan,
                    owner=resource_plan.requests[0].name,
                    prepared_kind="calculation",
                )
                resource_prepare = ledger.prepared_call
            system = self._create_native_system(
                context, native_atoms, charge, multiplicity
            )
            if provider_transaction is not None:
                provider_transaction.system = system
            if self._auxiliary_basis is not None:
                auxiliary_system = self._create_native_system(
                    context,
                    native_atoms,
                    charge,
                    multiplicity,
                    self._auxiliary_basis,
                )
                if provider_transaction is not None:
                    provider_transaction.auxiliary_system = auxiliary_system
            method_descriptor = self._method_descriptor(
                auxiliary_system if auxiliary_system.value else None,
                resource_plan=resource_plan,
                ks_options=effective_ks_options,
                systems=(native_atoms,),
            )

            def prepare() -> typing.Any:
                intent = getattr(self, "_provider_initialization_intent", None)
                if intent is not None:
                    from ._provider_initialization_native import (
                        prepare as prepare_intent,
                    )

                    return prepare_intent(
                        self._library,
                        context,
                        system,
                        ctypes.byref(method_descriptor),
                        ctypes.byref(calculation),
                        intent,
                    )
                if resource_prepare is not None:
                    return resource_prepare(
                        context,
                        system,
                        ctypes.byref(method_descriptor),
                        ledger.handle,
                        ctypes.byref(calculation),
                    )
                return self._library.generativeqc_calculation_prepare(
                    context,
                    system,
                    ctypes.byref(method_descriptor),
                    ctypes.byref(calculation),
                )

            if resource_plan is None:
                _native.check(self._library, prepare(), context=context)
            else:
                from .resources_native import check_resource_status, observe_method_call

                status, resource_diagnostics = observe_method_call(
                    self._library,
                    resource_plan,
                    ledger,
                    prepare,
                    owner=resource_plan.requests[0].name,
                    phase="preparation",
                    native_managed=resource_prepare is not None,
                )
                if status != _native.STATUS_SUCCESS:
                    check_resource_status(self._library, status, resource_diagnostics)
            force_storage = (
                (ctypes.c_double * (3 * len(native_atoms)))()
                if compute_forces
                else None
            )
            result_descriptor = _native.ResultDescriptor(
                ctypes.sizeof(_native.ResultDescriptor),
                _native.ABI_VERSION,
                0.0,
                force_storage,
                len(force_storage) if force_storage is not None else 0,
                0,
                0.0,
                0.0,
                0,
                _native.BACKEND_CPU_REFERENCE,
            )
            component_buffers = {
                method: (ctypes.c_double * (3 * len(native_atoms)))()
                if compute_forces
                else None
                for method in component_methods
            }
            component_descriptors = {
                method: _native.ResultDescriptor(
                    ctypes.sizeof(_native.ResultDescriptor),
                    _native.ABI_VERSION,
                    0.0,
                    buffer,
                    len(buffer) if buffer is not None else 0,
                    0,
                    0.0,
                    0.0,
                    0,
                    _native.BACKEND_CPU_REFERENCE,
                )
                for method, buffer in component_buffers.items()
            }

            def execute() -> int:
                if density_capture is not None:
                    return density_capture.execute(calculation, result_descriptor)
                if not component_methods:
                    return self._library.generativeqc_calculation_execute(
                        calculation, ctypes.byref(result_descriptor)
                    )
                unrestricted = self._method_name in ("ump2", "uccsd(t)")
                hf_method = "uhf" if unrestricted else "rhf"
                mp2_method = "ump2" if unrestricted else "mp2"
                return self._library.generativeqc_calculation_execute_components_v1(
                    calculation,
                    ctypes.byref(result_descriptor),
                    ctypes.byref(component_descriptors[hf_method])
                    if hf_method in component_descriptors
                    else None,
                    ctypes.byref(component_descriptors[mp2_method])
                    if mp2_method in component_descriptors
                    else None,
                )

            if resource_plan is None:
                status = execute()
            else:
                status, resource_diagnostics = observe_method_call(
                    self._library,
                    resource_plan,
                    ledger,
                    execute,
                    owner=resource_plan.requests[0].name,
                    previous=resource_diagnostics,
                    native_managed=resource_prepare is not None,
                )
            try:
                if resource_diagnostics is None:
                    _native.check(self._library, status, context=context)
                else:
                    from .resources_native import check_resource_status

                    check_resource_status(self._library, status, resource_diagnostics)
            except (RuntimeError, MemoryError) as error:
                # The ordinary checker already attaches the context detail.
                if resource_diagnostics is not None:
                    detail = self._library.generativeqc_context_get_last_detail(context)
                    if detail:
                        error.args = (f"{error}: {detail.decode('utf-8')}",)
                raise
            forces = (
                np.ctypeslib.as_array(force_storage).copy().reshape(-1, 3)
                if force_storage is not None
                else None
            )
            correlation = (
                _read_correlation_result(self._library, calculation, context=context)
                if self._method in _CORRELATED_METHODS
                else None
            )
            cc_performance = (
                _read_cc_performance_result(self._library, calculation, context=context)
                if self._method in _COUPLED_CLUSTER_METHODS
                else None
            )
            physical_residual_rms = None
            scf_diag = _native.ScfDiagnostic(
                ctypes.sizeof(_native.ScfDiagnostic), _native.ABI_VERSION
            )
            scf_status = self._library.generativeqc_calculation_get_scf_diagnostic(
                calculation, ctypes.byref(scf_diag)
            )
            if scf_status != _native.STATUS_NOT_IMPLEMENTED:
                _native.check(self._library, scf_status, context=context)
                physical_residual_rms = scf_diag.physical_residual_rms
            backend = (
                "cuda"
                if result_descriptor.executed_backend == _native.BACKEND_CUDA
                else "cpu_reference"
            )
            ks_diagnostic = None
            ks_transport_diagnostic = None
            if self._ks_options is not None:
                from .ks_diagnostics import (
                    read_ks_diagnostic,
                    read_ks_transport_diagnostic,
                )

                ks_diagnostic = read_ks_diagnostic(
                    self._library,
                    calculation,
                    expected_domain=self._ks_options.scf_domain,
                )
                ks_transport_diagnostic = read_ks_transport_diagnostic(
                    self._library, calculation
                )
            native_result = Result(
                **(
                    density_capture.analyze(context, system)
                    if density_capture is not None
                    else {}
                ),
                energy=result_descriptor.energy,
                forces=forces,
                converged=bool(result_descriptor.converged),
                iterations=result_descriptor.iterations,
                energy_change=result_descriptor.energy_change,
                density_rms=result_descriptor.density_rms,
                executed_backend=backend,
                resource_diagnostics=resource_diagnostics,
                precision=self._precision_report(calculation),
                incremental_direct_jk=self._incremental_direct_jk_diagnostic(
                    calculation
                ),
                basis_metadata=self.basis_metadata(
                    native_atoms, charge=charge, multiplicity=multiplicity
                ),
                accuracy=self._accuracy_assessment(
                    native_atoms,
                    charge,
                    multiplicity,
                    bool(result_descriptor.converged),
                ),
                correlation=correlation,
                cc_performance=cc_performance,
                physical_residual_rms=physical_residual_rms,
                ks_diagnostic=ks_diagnostic,
                exchange_provider=self._ks_options.exchange_provider
                if self._ks_options
                else None,
                initial_guess=read_initial_guess_diagnostic(self._library, calculation),
                ks_transport_diagnostic=ks_transport_diagnostic,
            )
            if component_outputs is not None:
                for method, descriptor in component_descriptors.items():
                    buffer = component_buffers[method]
                    component_outputs[method] = Result(
                        energy=descriptor.energy,
                        forces=np.ctypeslib.as_array(buffer)
                        .reshape(len(native_atoms), 3)
                        .copy()
                        if buffer is not None
                        else None,
                        converged=bool(descriptor.converged),
                        iterations=descriptor.iterations,
                        energy_change=descriptor.energy_change,
                        density_rms=descriptor.density_rms,
                        executed_backend="cuda"
                        if descriptor.executed_backend == _native.BACKEND_CUDA
                        else "cpu_reference",
                        correlation=_read_correlation_result(
                            self._library,
                            calculation,
                            context=context,
                            mp2_component=True,
                        )
                        if method in ("mp2", "ump2")
                        else None,
                    )
            return native_result
        except BaseException as error:
            primary_error = error
            raise
        finally:
            if provider_transaction is not None:
                provider_transaction.budget_lease = ledger
                provider_transaction.close_preserving_primary(primary_error)
            else:
                if calculation.value:
                    self._library.generativeqc_calculation_destroy(calculation)
                if system.value:
                    self._library.generativeqc_system_destroy(system)
                if auxiliary_system.value:
                    self._library.generativeqc_system_destroy(auxiliary_system)
                if self._singlepoint_context is None:
                    self._library.generativeqc_context_destroy(context)
                if ledger is not None:
                    ledger.close()
