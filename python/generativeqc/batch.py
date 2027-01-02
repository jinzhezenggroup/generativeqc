"""Persistent ragged-batch interface backed by the native fleet plan."""

from __future__ import annotations

import ctypes
import os
import typing
from contextlib import nullcontext, suppress
from copy import deepcopy
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Self

import numpy as np

from . import _native
from ._api_types import Atom, MethodCapabilities
from ._batch_diagnostics import (
    DensityFittingMetricDiagnostic,
    EigensolverDiagnostic,
    InactiveEigensolverProfileEntry,
    PppsQueueProfile,
    ShellClassProfileEntry,
    read_density_fitting_metric_diagnostics,
    read_eigensolver_diagnostics,
    read_inactive_eigensolver_profile,
    read_ppps_queue_profile,
    read_shell_class_profile,
)
from ._result_translation import (
    backend_name,
    copy_force_array,
    status_message,
)
from ._result_translation import (
    read_cc_performance_result as _read_cc_performance_result,
)
from ._result_translation import (
    read_correlation_result as _read_correlation_result,
)
from ._result_translation import read_spin_squared as _read_spin_squared
from ._warm_state import WarmStartState
from .host_resources import HostResources
from .ks_diagnostics import (
    KsDiagnostic,
    KsTransportDiagnostic,
    read_ks_diagnostic,
    read_ks_transport_diagnostic,
)

if typing.TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from ._api_types import CcPerformanceResult, CorrelationResult
    from .accuracy import AccuracyAssessment
    from .calculator import Calculator
    from .periodic import Cell, PeriodicMetadata
    from .precision_policy import PrecisionValidation


_GFN2_SCC_DISPOSITION_NAMES: tuple[str, ...] = (
    "fresh_requested",
    "warm_state_reused",
    "warm_fallback_to_fresh",
    "fresh_no_prior_state",
    "fresh_cleared",
    "fresh_prior_solve_failed",
    "fresh_topology_or_policy_changed",
    "fresh_invalidated_state",
)


@dataclass(frozen=True)
class BatchItemResult:
    "Result for one input-indexed ragged-batch member.\n\nEnergy is in Hartree and optional forces are in Hartree/Bohr. Inspect\n``succeeded`` or ``status`` before consuming a member's numerical outputs."

    index: int
    status: int
    status_message: str
    energy: float
    forces: np.ndarray | None
    converged: bool
    iterations: int
    energy_change: float
    density_rms: float
    executed_backend: str
    bucket_id: int
    warm_start_used: bool
    warm_start_fallback: bool
    basis_metadata: dict = field(default_factory=dict)
    accuracy: AccuracyAssessment | None = None
    restart_origin: str = "cold"
    # Complete target-execution count, including certified discarded attempts;
    # the KS snapshot below describes only the returned attempt. None is unknown.
    fock_builds: int | None = None
    # None means this item did not complete a solve, or the library predates the query.
    precision: dict | None = None
    incremental_direct_jk: dict | None = None
    # Physical commutator at the returned density; absent for unsupported methods.
    physical_residual_rms: float | None = None
    ks_diagnostic: KsDiagnostic | None = None
    exchange_provider: str | None = None
    correlation: CorrelationResult | None = None
    cc_performance: CcPerformanceResult | None = None
    dispersion: object | None = None
    initial_guess: dict | None = None
    precision_validation: PrecisionValidation | None = None
    status_detail: str | None = None
    scc_state: dict[str, typing.Any] | None = None
    spin_squared: float | None = None
    stress: np.ndarray | None = None
    periodic: PeriodicMetadata | None = None

    @property
    def succeeded(self) -> bool:
        """Report whether the native item status indicates success."""
        return self.status == _native.STATUS_SUCCESS


@dataclass(frozen=True)
class BatchResult:
    """Input-ordered results for a ragged batch; forces are never padded.

    ``energies`` is a fresh float64 vector in Hartree with NaN for failed
    items. Check status before using an item's raw scalar diagnostics.
    ``raise_for_failures`` raises RuntimeError with item indices and details.
    See :ref:`python-results-values` and :ref:`python-results-ownership`."""

    items: tuple[BatchItemResult, ...]
    precision_validation: dict | None = None

    @property
    def energies(self) -> np.ndarray:
        """Return float64 item energies, substituting NaN for failed items."""
        return np.asarray(
            [item.energy if item.succeeded else np.nan for item in self.items],
            dtype=np.float64,
        )

    @property
    def failure_indices(self) -> tuple[int, ...]:
        """Return the indices of items whose native status indicates failure."""
        return tuple(item.index for item in self.items if not item.succeeded)

    @property
    def succeeded(self) -> bool:
        """Report whether every item in the batch succeeded."""
        return not self.failure_indices

    def raise_for_failures(self) -> None:
        """Raise RuntimeError listing failed indices, messages and available details."""
        failures = []
        for item in self.items:
            if item.succeeded:
                continue
            message = f"{item.index}: {item.status_message}"
            if item.status_detail is not None:
                message += f" ({item.status_detail})"
            failures.append(message)
        if failures:
            raise RuntimeError("batched item failures: " + "; ".join(failures))


@dataclass(frozen=True)
class _ProgressiveNativeHandleTransfer:
    """Prepared-batch handles offered for synchronous native ownership."""

    batch: int
    context: int
    owner: typing.Any = field(repr=False, compare=False)

    def commit(self) -> None:
        """Mark the offered handles borrowed by Python and owned by native code."""
        self.owner._progressive_native_handles_owned = True


class PreparedBatch:
    """Persistent topology-aware native fleet plan.

    The object is not concurrently re-entrant because successful executions
    may update per-system warm-start densities. Use separate plans for
    concurrent callers. Warm-start updates can be frozen after an initial
    execution when reproducible replays from one fixed dm0 are required.

    Coordinates are in Bohr; energies and forces use Hartree and Hartree/Bohr.
    Use context-managed lifetime or explicit ``close``. Result arrays outlive
    the plan. See :ref:`python-batch-values`, :ref:`python-batch-errors`,
    :ref:`python-batch-ownership` and :ref:`python-batch-backends`."""

    @property
    def capabilities(self) -> MethodCapabilities:
        """Report execution-context capabilities inherited from the calculator."""
        return self._calculator.capabilities

    # Compatibility views preserve the private attributes used by checkpoint
    # and progressive helpers while making WarmStartState their single owner.
    @property
    def _warm_enabled(self) -> bool:
        return self._warm_state.enabled

    @_warm_enabled.setter
    def _warm_enabled(self, value: bool) -> None:
        self._warm_state.enabled = bool(value)

    @property
    def _warm_updates(self) -> bool:
        return self._warm_state.updates

    @_warm_updates.setter
    def _warm_updates(self, value: bool) -> None:
        self._warm_state.updates = bool(value)

    @property
    def _warm_metadata(self) -> list[dict[str, typing.Any] | None]:
        return self._warm_state.metadata

    @_warm_metadata.setter
    def _warm_metadata(self, value: list[dict[str, typing.Any] | None]) -> None:
        if len(value) != self._warm_state.item_count:
            raise ValueError("warm-start metadata must match the batch size")
        self._warm_state.metadata = value

    @property
    def _restart_indices(self) -> set[int]:
        return self._warm_state.restart_indices

    @_restart_indices.setter
    def _restart_indices(self, value: set[int]) -> None:
        self._warm_state.restart_indices = value

    @property
    def _projection_indices(self) -> set[int]:
        return self._warm_state.projection_indices

    @_projection_indices.setter
    def _projection_indices(self, value: set[int]) -> None:
        self._warm_state.projection_indices = value

    @property
    def projection_diagnostics(self) -> dict[str, typing.Any] | None:
        """Return the most recent warm-start projection diagnostics, if any."""
        return self._warm_state.projection_diagnostics

    @projection_diagnostics.setter
    def projection_diagnostics(self, value: dict[str, typing.Any] | None) -> None:
        """Replace the stored warm-start projection diagnostics."""
        self._warm_state.projection_diagnostics = value

    @property
    def checkpoint_diagnostics(self) -> dict[str, typing.Any] | None:
        """Return the most recent warm-start checkpoint diagnostics, if any."""
        return self._warm_state.checkpoint_diagnostics

    @checkpoint_diagnostics.setter
    def checkpoint_diagnostics(self, value: dict[str, typing.Any] | None) -> None:
        """Replace the stored warm-start checkpoint diagnostics."""
        self._warm_state.checkpoint_diagnostics = value

    def __init__(
        self,
        calculator: Calculator,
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
        _cold_rks_fock: _native.RksColdFockOptions | None = None,
        _hessian_request: typing.Any = None,
        _resource_properties: frozenset[str] | None = None,
    ) -> None:
        """Prepare native systems and method resources for repeated batch evaluation.

        Charges and multiplicities default to zero and one per system. Explicit
        sequences must match the nonempty batch; an optional resource plan must
        match the requested systems, method, and calculator budget. Compiled
        user XC does not support CUDA batch resource plans. A shared host cap
        additionally requires an admitted CPU KS, Direct CPU Hessian, or Direct
        CUDA KS resource plan.
        """
        self._validate_init_arguments(
            calculator=calculator,
            systems=systems,
            ks_export=ks_export,
            resource_plan=resource_plan,
            host_resources=host_resources,
            host_hessian_workspace_bytes=host_hessian_workspace_bytes,
            _cold_rks_fock=_cold_rks_fock,
            _hessian_request=_hessian_request,
            shell_class_profiling=shell_class_profiling,
            inactive_eigensolver_profiling=inactive_eigensolver_profiling,
        )
        self._initialize_batch_systems_and_state(
            calculator=calculator,
            systems=systems,
            charges=charges,
            multiplicities=multiplicities,
            warm_start=warm_start,
            ks_export=ks_export,
            resource_plan=resource_plan,
            host_hessian_workspace_bytes=host_hessian_workspace_bytes,
            _hessian_request=_hessian_request,
            _resource_properties=_resource_properties,
        )
        plan_ctx = self._resolve_batch_resource_plan(
            calculator=calculator,
            ks_export=ks_export,
            resource_plan=resource_plan,
            host_resources=host_resources,
            host_hessian_workspace_bytes=host_hessian_workspace_bytes,
            _cold_rks_fock=_cold_rks_fock,
            _hessian_request=_hessian_request,
            shell_class_profiling=shell_class_profiling,
            inactive_eigensolver_profiling=inactive_eigensolver_profiling,
        )
        self._prepare_native_batch(
            calculator=calculator,
            warm_start=warm_start,
            ks_export=ks_export,
            shell_class_profiling=shell_class_profiling,
            inactive_eigensolver_profiling=inactive_eigensolver_profiling,
            host_resources=host_resources,
            _cold_rks_fock=_cold_rks_fock,
            plan_ctx=plan_ctx,
        )

    def _validate_init_arguments(
        self,
        *,
        calculator: Calculator,
        systems: Sequence[Iterable[Atom | tuple[str | int, Sequence[float]]]],
        ks_export: bool,
        resource_plan: typing.Any,
        host_resources: HostResources | None,
        host_hessian_workspace_bytes: int | None,
        _cold_rks_fock: _native.RksColdFockOptions | None,
        _hessian_request: typing.Any,
        shell_class_profiling: bool,
        inactive_eigensolver_profiling: bool,
    ) -> None:
        """Fail closed on invalid constructor arguments before allocating native or Python state."""
        if not systems:
            raise ValueError("a batch requires at least one system")
        if (
            resource_plan is not None
            and calculator._device_name == "cuda"
            and calculator._compiled_user_xc is not None
        ):
            raise NotImplementedError(
                "compiled user XC does not support CUDA batch resource plans"
            )
        if host_resources is not None and not isinstance(host_resources, HostResources):
            raise TypeError("host_resources must be a HostResources instance")
        if host_hessian_workspace_bytes is not None:
            from generative_compiler.common.resources import checked_bytes

            checked_bytes(host_hessian_workspace_bytes, "host Hessian workspace")
            if not host_hessian_workspace_bytes or host_resources is None:
                raise ValueError(
                    "host Hessian workspace must be positive and needs HostResources"
                )
            if not (
                ks_export
                and calculator._native_cpu_second_order
                and (_hessian_request is None or resource_plan is not None)
                and _cold_rks_fock is None
                and not shell_class_profiling
                and not inactive_eigensolver_profiling
            ):
                raise NotImplementedError(
                    "host Hessian workspace requires an ordinary linked CPU derivative batch"
                )
        if _cold_rks_fock is not None and (
            resource_plan is not None or len(systems) != 1
        ):
            raise NotImplementedError(
                "cold RKS Fock damping requires one unprofiled native item"
            )
        if not isinstance(ks_export, bool):
            raise TypeError("ks_export must be a boolean")
        if not ks_export and not (
            calculator._device_name == "cpu"
            and calculator._capabilities.family == "density_functional"
        ):
            raise ValueError("ks_export=False requires a CPU DFT calculator")
        if _hessian_request is not None and resource_plan is None:
            raise ValueError(
                "native Hessian capacity requires its composed resource plan"
            )

    def _initialize_batch_systems_and_state(
        self,
        *,
        calculator: Calculator,
        systems: Sequence[Iterable[Atom | tuple[str | int, Sequence[float]]]],
        charges: Sequence[int] | None,
        multiplicities: Sequence[int] | None,
        warm_start: bool,
        ks_export: bool,
        resource_plan: typing.Any,
        host_hessian_workspace_bytes: int | None,
        _hessian_request: typing.Any,
        _resource_properties: frozenset[str] | None,
    ) -> None:
        """Normalize input systems/charges/multiplicities and initialize baseline batch attributes."""
        self._host_hessian_workspace_bytes = host_hessian_workspace_bytes
        self._ks_export = ks_export
        self._hessian_request = _hessian_request
        self._last_statuses = None
        self._dispersion_batch: typing.Any = None
        self._native_dispersion: typing.Any = None
        self._intrinsic_dispersion_energy = (
            calculator._method == _native.METHOD_PBE_D4_RKS
        )
        # The KS ResourcePlan reserves one serialized generated-force staging cap.
        # Keep one retained execution per PreparedBatch and reprepare on topology drift.
        self._stationary_cuda_execution: typing.Any = None
        self._snapshot_grid_cache: typing.Any = None
        self._calculator = calculator
        self._initial_guess_spec = calculator._initial_guess
        self._library = calculator._library
        from .periodic import _normalize_batch_systems

        self._systems, self._periodic_cells = _normalize_batch_systems(
            systems,
            method_name=getattr(
                calculator,
                "_method_name",
                getattr(
                    getattr(calculator, "_capabilities", None),
                    "method",
                    "<unknown>",
                ),
            ),
            capabilities=getattr(calculator, "_capabilities", None),
            operation="PreparedBatch",
        )
        if any(not system for system in self._systems):
            raise ValueError("every batch item requires at least one atom")
        count = len(self._systems)
        self._warm_state = WarmStartState(count, enabled=warm_start)
        if self._periodic_cells is not None:
            if calculator._method != _native.METHOD_GFN2_XTB:
                raise NotImplementedError(
                    f"periodic PreparedBatch execution is not yet admitted for "
                    f"{calculator._method_name!r}; use Calculator.singlepoint for "
                    f"periodic {calculator._method_name!r}"
                )
            default_charges = tuple(cell.charge for cell in self._periodic_cells)
            default_mults = tuple(cell.multiplicity for cell in self._periodic_cells)
            self._charges = default_charges if charges is None else tuple(charges)
            self._multiplicities = (
                default_mults if multiplicities is None else tuple(multiplicities)
            )
            if len(self._charges) != count or len(self._multiplicities) != count:
                raise ValueError("charges and multiplicities must match the batch size")
            for idx, cell in enumerate(self._periodic_cells):
                if self._charges[idx] != cell.charge:
                    raise ValueError(
                        f"charges[{idx}]={self._charges[idx]} conflicts with Cell.charge={cell.charge}"
                    )
                if self._multiplicities[idx] != cell.multiplicity:
                    raise ValueError(
                        f"multiplicities[{idx}]={self._multiplicities[idx]} conflicts with "
                        f"Cell.multiplicity={cell.multiplicity}"
                    )
                if cell.charge != 0:
                    raise NotImplementedError(
                        f"periodic {calculator._method_name!r} currently requires "
                        "electrically neutral cells (charge == 0)"
                    )
        else:
            self._charges = (
                tuple(0 for _ in range(count)) if charges is None else tuple(charges)
            )
            self._multiplicities = (
                tuple(1 for _ in range(count))
                if multiplicities is None
                else tuple(multiplicities)
            )
            if len(self._charges) != count or len(self._multiplicities) != count:
                raise ValueError("charges and multiplicities must match the batch size")
        self._ks_profile_selection = calculator._effective_ks_selection(
            self._systems,
            charges=self._charges,
            multiplicities=self._multiplicities,
        )
        self._effective_ks_options = self._ks_profile_selection.options
        self.resource_plan = resource_plan
        self._planned_properties = (
            frozenset({"energy"})
            if host_hessian_workspace_bytes is not None
            else _resource_properties
        )
        self._packed_force_plan = False
        self._dense_force_plan = False
        self._cpu_df_plan = False
        self._cpu_df_force_plan = False
        self._cpu_direct_host_plan = False
        self._cpu_direct_host_force_plan = False
        self._cuda_ks_host_plan = False
        from ._cpu_force_resources import qualified_direct_semilocal_context

        self._output_aware_cpu_forces = qualified_direct_semilocal_context(calculator)
        if (
            calculator._capabilities.family == "density_functional"
            and resource_plan is not None
        ):
            ks_request = next(
                (request for request in resource_plan.requests if request.name == "ks"),
                None,
            )
            if ks_request is not None:
                self._planned_properties = ks_request.identity.observables
        # Native D4 joins the existing CPU hybrid energy-only replay contract.
        self._cpu_hybrid_energy_plan = (
            (resource_plan is not None or calculator._resource_budget is not None)
            and frozenset(self._planned_properties or ()) == {"energy"}
            and calculator._direct_cpu_sealed_energy_plan(self._effective_ks_options)
        )
        prepared_properties = (
            calculator._resource_properties(self._planned_properties)
            if self._output_aware_cpu_forces or self._cpu_hybrid_energy_plan
            else calculator._capabilities.supported_properties
        )
        for atoms in self._systems:
            calculator._preflight_hf_basis(
                atoms, compute_forces="forces" in prepared_properties
            )
        self.resource_diagnostics = None
        self._resource_ledger = None
        self._resource_prepare = None
        self._fixed_ks_resource_replay = None
        self._allow_native_dense_force_replay = True

    def _resolve_batch_resource_plan(
        self,
        *,
        calculator: Calculator,
        ks_export: bool,
        resource_plan: typing.Any,
        host_resources: HostResources | None,
        host_hessian_workspace_bytes: int | None,
        _cold_rks_fock: _native.RksColdFockOptions | None,
        _hessian_request: typing.Any,
        shell_class_profiling: bool,
        inactive_eigensolver_profiling: bool,
    ) -> dict[str, typing.Any]:
        """Compose or validate the global ResourcePlan, bind host/device leases, and compute basis metadata."""
        dispersion_request = None
        resource_native_name = None
        native_graph = calculator._dispersion_method_ir
        request = None
        requests: tuple[typing.Any, ...] = ()
        if (
            resource_plan is not None
            or calculator._resource_budget is not None
            or host_hessian_workspace_bytes is not None
        ):
            if self._periodic_cells is not None:
                from ._resources_periodic import periodic_resource_request

                request = periodic_resource_request(
                    calculator,
                    self._periodic_cells,
                    properties=self._planned_properties,
                )
                requests = (request,)
            else:
                from ._named_ks import select_resource_program
                from .resources_ks import (
                    native_cpu_df_program,
                    native_dense_force_request,
                )

                native_graph = calculator._resource_dispersion_graph()
                share_native_program = (
                    calculator._device_name == "cuda" and native_graph is not None
                )
                request = calculator._resource_request(
                    self._systems,
                    charges=self._charges,
                    multiplicities=self._multiplicities,
                    ks_options=self._effective_ks_options,
                    properties=self._planned_properties,
                    **(
                        {"_include_native_program": True}
                        if share_native_program
                        else {}
                    ),
                )
                if share_native_program:
                    request, resource_native_name = request
                else:
                    resource_native_name = native_cpu_df_program(request)
                    self._cpu_df_plan = resource_native_name is not None
                    self._cpu_df_force_plan = (
                        self._cpu_df_plan and "forces" in request.identity.observables
                    )
                    if self._cpu_df_force_plan and not ks_export:
                        raise ValueError("CPU DF force plans require ks_export=True")
                    if not self._cpu_df_plan:
                        resource_native_name = select_resource_program(
                            calculator, request
                        )
                # Both supplied and internally planned packed requests must bind
                # the force promise before native preparation and replay setup.
                self._packed_force_plan = bool(
                    calculator._cpu_packed_eri_maximum_bytes
                    and "forces" in request.identity.observables
                )
                if self._packed_force_plan and not ks_export:
                    raise ValueError("packed force plans require ks_export=True")
                # Implicit calculator budgets also create a plan here; its force
                # authority has the same preparation and replay requirements.
                self._dense_force_plan = native_dense_force_request(request)
                private_host_budget_requested = host_resources is None and (
                    (
                        resource_plan is not None
                        and resource_plan.budget.host_bytes is not None
                    )
                    or (
                        calculator._resource_budget is not None
                        and calculator._resource_budget.host_bytes is not None
                    )
                )
                if (
                    (host_resources is not None or private_host_budget_requested)
                    and host_hessian_workspace_bytes is None
                    and not self._cpu_df_plan
                    and calculator._device_name == "cpu"
                    and request.name == "ks"
                    and request.identity.backend == "cpu"
                    and calculator._density_fitting_mode == _native.DENSITY_FITTING_NONE
                    and calculator._precision_mode == _native.PRECISION_FP64
                    and calculator._compiled_user_xc is None
                    and (
                        calculator._ks_options is None
                        or not calculator._ks_options.has_nonlocal_correlation
                    )
                ):
                    if host_resources is not None:
                        from ._named_ks import select_named_program

                        native_graph = calculator.method_ir
                        resource_native_name = (
                            resource_native_name
                            or select_named_program(
                                self._library,
                                native_graph,
                                _native.BACKEND_CPU_REFERENCE,
                            )
                        )
                    elif resource_native_name is None:
                        # Private host budgets only opt into the native lease for
                        # qualified graphs; unqualified graphs keep the base route.
                        from ._named_ks import direct_cpu_host_program

                        candidate_graph = calculator.method_ir
                        qualified_name = direct_cpu_host_program(
                            self._library, candidate_graph
                        )
                        if qualified_name is not None:
                            native_graph = candidate_graph
                            resource_native_name = qualified_name
                dispersion_request = calculator._dispersion_resource_request(
                    self._systems,
                    request,
                    **(
                        {"_native_ks": resource_native_name is not None}
                        if share_native_program
                        else {}
                    ),
                )
                requests = (
                    (request,)
                    if dispersion_request is None
                    else (request, dispersion_request)
                )
            if resource_plan is None:
                from generative_compiler.common.resources import ResourceBudget

                from .resources_planning import plan_resources

                self.resource_plan = plan_resources(
                    requests,
                    calculator._resource_budget or ResourceBudget(),
                    library=self._library,
                )
            else:
                owned = {r.name: r for r in resource_plan.requests}
                for expected in requests:
                    if owned.get(expected.name) != expected:
                        raise ValueError(
                            f"prepared {expected.name.upper()} inputs differ from the global resource plan"
                        )
                if (
                    calculator._resource_budget is not None
                    and resource_plan.budget != calculator._resource_budget
                ):
                    raise ValueError(
                        "global resource plan differs from the calculator budget"
                    )
            self.resource_plan.require_feasible()
            if resource_plan is not None:
                from .resources_planning import validate_resource_plan

                validate_resource_plan(self.resource_plan, library=self._library)
            if _hessian_request is not None:
                from ._hessian_resources import HESSIAN_RESOURCE_OWNER

                if not any(
                    component.name == HESSIAN_RESOURCE_OWNER
                    and component == _hessian_request
                    and component.identity.backend == request.identity.backend
                    for component in self.resource_plan.requests
                ):
                    raise ValueError("Hessian request does not match its resource plan")
            if request.identity.backend == "cuda" and self._periodic_cells is None:
                from .resources_native import NativeDeviceLedger

                components = (
                    (dispersion_request.name,)
                    if resource_native_name is not None
                    and dispersion_request is not None
                    else ()
                )
                if _hessian_request is not None:
                    components = (*components, HESSIAN_RESOURCE_OWNER)
                self._resource_ledger = NativeDeviceLedger(
                    self._library,
                    self.resource_plan,
                    owner=request.name,
                    prepared_kind="batch",
                    component_owners=components,
                )
                self._resource_prepare = self._resource_ledger.prepared_call
            if request.identity.backend == "cuda" and (
                shell_class_profiling or inactive_eigensolver_profiling
            ):
                raise NotImplementedError(
                    "CUDA resource plans exclude optional profiling allocations"
                )
        host_hessian_budget = None
        if host_hessian_workspace_bytes is not None:
            from generative_compiler.common.resources import MAX_BYTES

            if resource_native_name is None and native_graph is None:
                from ._named_ks import select_named_program

                native_graph = calculator.method_ir
                resource_native_name = select_named_program(
                    self._library, native_graph, _native.BACKEND_CPU_REFERENCE
                )
            if (
                resource_native_name is None
                or self._cpu_df_plan
                or any(
                    component not in requests and component != _hessian_request
                    for component in self.resource_plan.requests
                )
            ):
                raise NotImplementedError(
                    "host Hessian workspace requires a named Direct CPU primal resource plan"
                )
            self._dense_force_plan = False
            host_hessian_budget = (
                self.resource_plan.budget.limits().get("host", MAX_BYTES),
                host_hessian_workspace_bytes,
            )
        cuda_host_observables = frozenset(
            request.identity.observables if request is not None else ()
        )
        self._cuda_ks_host_plan = (
            request is not None
            and host_resources is not None
            and self._resource_ledger is not None
            and request.name == "ks"
            and "energy" in cuda_host_observables
            and cuda_host_observables <= {"energy", "forces"}
            and dispersion_request is None
            and _hessian_request is None
            and _cold_rks_fock is None
        )
        self._cuda_ks_host_force_plan = (
            self._cuda_ks_host_plan and "forces" in cuda_host_observables
        )
        direct_host_observables = (
            frozenset(request.identity.observables)
            if self.resource_plan is not None
            else frozenset()
        )
        direct_host_correction = False
        if dispersion_request is not None:
            from .resources_d4 import cpu_native_only_request

            direct_host_correction = cpu_native_only_request(dispersion_request)

        bound_direct_3c = (
            self.resource_plan is not None
            and direct_host_correction
            and not self._cpu_df_plan
            and calculator._density_fitting_mode == _native.DENSITY_FITTING_NONE
            and calculator._cpu_r2scan3c_catalog_binding() is not None
        )

        private_direct_host_qualified = False
        if (
            host_resources is None
            and not bound_direct_3c
            and self.resource_plan is not None
            and self.resource_plan.budget.host_bytes is not None
            and resource_native_name is not None
            and request is not None
            and hasattr(
                self._library,
                "generativeqc_batch_prepare_named_ks_with_direct_host_resources_v1",
            )
        ):
            from ._named_ks import (
                _DIRECT_CPU_HYBRID_D4_PROGRAMS,
                direct_cpu_host_program,
            )
            from .basis import BasisSet

            basis_has_ecp = isinstance(calculator._basis, BasisSet) and any(
                element.ecp_core_electrons for element in calculator._basis.elements
            )
            private_direct_host_qualified = (
                direct_cpu_host_program(self._library, native_graph) is not None
                and "incremental_direct_jk" not in request.identity.schedule
                and (
                    not calculator._cpu_packed_eri_maximum_bytes
                    or (
                        calculator._basis_representation == _native.BASIS_SPHERICAL
                        and resource_native_name not in _DIRECT_CPU_HYBRID_D4_PROGRAMS
                    )
                )
                and (
                    calculator._initial_guess is None
                    or (native_graph is not None and native_graph.spin == "unpolarized")
                )
                and (dispersion_request is None or not basis_has_ecp)
                and (
                    "forces" in direct_host_observables
                    or (
                        resource_plan is not None
                        and calculator._direct_cpu_sealed_energy_plan(
                            self._effective_ks_options
                        )
                    )
                )
            )

        self._cpu_direct_host_force_plan = "forces" in direct_host_observables
        self._cpu_direct_host_plan = (
            (
                host_resources is not None
                or bound_direct_3c
                or private_direct_host_qualified
            )
            and self.resource_plan is not None
            and calculator._device_name == "cpu"
            and request.name == "ks"
            and request.identity.backend == "cpu"
            and calculator._density_fitting_mode == _native.DENSITY_FITTING_NONE
            and calculator._precision_mode == _native.PRECISION_FP64
            and calculator._compiled_user_xc is None
            and (
                calculator._ks_options is None
                or not calculator._ks_options.has_nonlocal_correlation
            )
            and direct_host_observables
            in (frozenset({"energy"}), frozenset({"energy", "forces"}))
            and not self._cpu_df_plan
            and host_hessian_budget is None
            and _hessian_request is None
            and _cold_rks_fock is None
            and (dispersion_request is None or direct_host_correction)
            and resource_native_name is not None
            and (
                not self._cpu_direct_host_force_plan
                or ((self._dense_force_plan or self._packed_force_plan) and ks_export)
            )
        )
        if not self._cpu_direct_host_plan:
            self._cpu_direct_host_force_plan = False
            if bound_direct_3c:
                raise NotImplementedError(
                    "bound CPU Direct 3c plans require the native host lease"
                )
        self._cpu_hf_host_plan = (
            self.resource_plan is not None
            and request is not None
            and request.name == "hf"
            and request.identity.backend == "cpu"
            and calculator._device_name == "cpu"
            and calculator._method in (_native.METHOD_RHF, _native.METHOD_UHF)
            and calculator._density_fitting_mode
            in (_native.DENSITY_FITTING_NONE, _native.DENSITY_FITTING_CPU_REFERENCE)
            and calculator._precision_mode == _native.PRECISION_FP64
            and (
                host_resources is not None
                or self.resource_plan.budget.host_bytes is not None
            )
        )
        if host_resources is not None and not (
            self._cpu_df_plan
            or host_hessian_budget
            or self._cpu_direct_host_plan
            or self._cuda_ks_host_plan
            or self._cpu_hf_host_plan
        ):
            raise NotImplementedError(
                "shared host resources require a supported CPU HF, CPU KS, CPU Hessian, or CUDA KS energy/force plan"
            )
        self._model_signature = calculator._model_signature()
        fixed_cuda_d4 = (
            resource_native_name is not None
            and request.identity.backend == "cuda"
            and dispersion_request is not None
            and dispersion_request.name == "d4"
            and calculator._initial_guess is None
        )
        if (
            fixed_cuda_d4
            or self._packed_force_plan
            or self._dense_force_plan
            or self._cpu_df_plan
        ):
            # These plans cover the full output set across replay. No shape
            # query is needed until the planning or scientific inputs change.
            self._fixed_ks_resource_replay = (
                self._resource_replay_inputs(),
                request,
            )
        self._basis_metadata = tuple(
            calculator.basis_metadata(atoms, charge=charge, multiplicity=multiplicity)
            if not (fixed_cuda_d4 or self._cpu_df_plan)
            else calculator._basis_metadata_from_snapshot(
                atoms,
                charge=charge,
                multiplicity=multiplicity,
                model_signature=self._model_signature,
            )
            for atoms, charge, multiplicity in zip(
                self._systems, self._charges, self._multiplicities, strict=True
            )
        )
        self._atom_counts = tuple(len(system) for system in self._systems)
        self._atomic_numbers = tuple(
            tuple(atom.atomic_number for atom in system) for system in self._systems
        )
        return {
            "request": request,
            "dispersion_request": dispersion_request,
            "resource_native_name": resource_native_name,
            "native_graph": native_graph,
            "host_hessian_budget": host_hessian_budget,
        }

    def _prepare_native_batch(
        self,
        *,
        calculator: Calculator,
        warm_start: bool,
        ks_export: bool,
        shell_class_profiling: bool,
        inactive_eigensolver_profiling: bool,
        host_resources: HostResources | None,
        _cold_rks_fock: _native.RksColdFockOptions | None,
        plan_ctx: dict[str, typing.Any],
    ) -> None:
        """Create native context/system/batch handles, invoke preparation, and attach dispersion state."""
        request = plan_ctx["request"]
        dispersion_request = plan_ctx["dispersion_request"]
        resource_native_name = plan_ctx["resource_native_name"]
        native_graph = plan_ctx["native_graph"]
        host_hessian_budget = plan_ctx["host_hessian_budget"]
        count = len(self._systems)

        self._context = ctypes.c_void_p()
        self._batch = ctypes.c_void_p()
        self._owns_context = True
        self._progressive_native_handles_owned = False
        auxiliary_handle = ctypes.c_void_p()
        self._shell_class_profiling = shell_class_profiling
        self._inactive_eigensolver_profiling = inactive_eigensolver_profiling

        _native.check(
            self._library,
            self._library.generativeqc_context_create(
                ctypes.byref(calculator._context_descriptor()),
                ctypes.byref(self._context),
            ),
        )
        system_handles: list[ctypes.c_void_p] = []
        try:
            for idx, (atoms, charge, multiplicity) in enumerate(
                zip(self._systems, self._charges, self._multiplicities, strict=True)
            ):
                system_handles.append(
                    calculator._create_native_system(
                        self._context,
                        atoms,
                        charge,
                        multiplicity,
                        cell=(
                            None
                            if self._periodic_cells is None
                            else self._periodic_cells[idx]
                        ),
                    )
                )
            handle_array = (ctypes.c_void_p * count)(
                *(handle.value for handle in system_handles)
            )
            if calculator._auxiliary_basis is not None:
                auxiliary_handle = calculator._create_native_system(
                    self._context,
                    self._systems[0],
                    self._charges[0],
                    self._multiplicities[0],
                    calculator._auxiliary_basis,
                )
            method = calculator._method_descriptor(
                auxiliary_handle if auxiliary_handle.value else None,
                resource_plan=self.resource_plan,
                ks_options=self._effective_ks_options,
                systems=self._systems,
            )
            flags = _native.BATCH_ENABLE_WARM_STARTS if warm_start else 0
            if not ks_export:
                flags |= _native.BATCH_DISABLE_KS_EXPORT
            if shell_class_profiling:
                flags |= _native.BATCH_ENABLE_SHELL_CLASS_PROFILING
            if inactive_eigensolver_profiling:
                flags |= _native.BATCH_ENABLE_INACTIVE_EIGENSOLVER_PROFILING

            native_name = resource_native_name
            if (
                calculator._cpu_packed_eri_maximum_bytes
                or self._dense_force_plan
                or self._cpu_df_plan
            ):
                native_graph = calculator.method_ir
            if self._cpu_df_plan:
                import json

                catalog_manifest = json.loads(request.identity.schedule).get(
                    "cpu_df_catalog_manifest_identity"
                )
                if catalog_manifest is not None:
                    catalog_binding = calculator._cpu_r2scan3c_catalog_binding()
                    if (
                        catalog_binding != (native_name, catalog_manifest)
                        or native_graph is None
                        or native_graph.manifest_identity != catalog_manifest
                    ):
                        raise ValueError(
                            "CPU fitted 3c resource plan differs from the bound native catalog"
                        )
            if native_name is not None and calculator._cuda_intrinsic_pbe_d4:
                # Native catalog admission checks the electronic carrier and
                # replaces the scientific terms with the certified full graph.
                method.method = _native.METHOD_PBE_RKS
            if (
                native_graph is not None
                and self.resource_plan is None
                and (
                    calculator._precision_mode == _native.PRECISION_FP64
                    or (
                        calculator._device_name == "cuda"
                        and calculator._precision_mode == _native.PRECISION_AUTO
                    )
                )
            ):
                from ._named_ks import select_named_program

                native_name = select_named_program(
                    self._library,
                    native_graph,
                    _native.BACKEND_CUDA
                    if calculator._device_name == "cuda"
                    else _native.BACKEND_CPU_REFERENCE,
                )

            if calculator._cpu_packed_eri_maximum_bytes and native_name is None:
                raise NotImplementedError(
                    "packed ERI storage requires linked named KS preparation"
                )
            if self._dense_force_plan and native_name is None:
                raise NotImplementedError(
                    "native dense force plans require linked named KS"
                )
            if self._cpu_df_plan and native_name is None:
                raise NotImplementedError(
                    "CPU DF plans require linked named KS preparation"
                )

            def prepare() -> typing.Any:
                return self._dispatch_native_prepare(
                    calculator=calculator,
                    handle_array=handle_array,
                    count=count,
                    method=method,
                    flags=flags,
                    native_name=native_name,
                    native_graph=native_graph,
                    host_resources=host_resources,
                    host_hessian_budget=host_hessian_budget,
                    _cold_rks_fock=_cold_rks_fock,
                )

            if self.resource_plan is None:
                _native.check(
                    self._library,
                    prepare(),
                    context=(
                        self._context
                        if calculator._capabilities.family == "density_functional"
                        or calculator._method
                        in (
                            _native.METHOD_MP2,
                            _native.METHOD_UMP2,
                            _native.METHOD_RCCSD,
                            _native.METHOD_RCCSD_T,
                        )
                        # Automatic preparation carries build/domain/policy
                        # blockers in the context, not just its status enum.
                        or getattr(calculator, "_automatic_libxc_name", None)
                        is not None
                        else None
                    ),
                )
            else:
                from .resources_native import check_resource_status, observe_method_call

                status, self.resource_diagnostics = observe_method_call(
                    self._library,
                    self.resource_plan,
                    self._resource_ledger,
                    prepare,
                    owner=request.name,
                    phase="preparation",
                    native_managed=self._resource_prepare is not None,
                )
                check_resource_status(
                    self._library,
                    status,
                    self.resource_diagnostics,
                    context=(
                        self._context
                        if host_hessian_budget is not None
                        or self._cuda_ks_host_plan
                        or self._cpu_direct_host_plan
                        or self._cpu_hf_host_plan
                        else None
                    ),
                )
                from .resources_ks import configure_native_cuda_stationary_batch

                configure_native_cuda_stationary_batch(
                    self._library, self._batch, self.resource_plan
                )
                if self._packed_force_plan and not self._native_dft_force_eligible():
                    raise NotImplementedError(
                        "packed force plans require native derivatives for every prepared item"
                    )
                if self._cpu_df_force_plan and not self._native_dft_force_eligible():
                    raise NotImplementedError(
                        "CPU DF force plans require native derivatives for every prepared item"
                    )
                if (
                    self._dense_force_plan
                    and ks_export
                    and not self._native_dft_force_eligible()
                ):
                    raise NotImplementedError(
                        "native dense force plans require native derivatives for every prepared item"
                    )
            self._attach_batch_dispersion(
                calculator=calculator,
                native_name=native_name,
                native_graph=native_graph,
                dispersion_request=dispersion_request,
            )
        except Exception:
            # Construction owns native handles before resource-status conversion,
            # which can raise MemoryError as well as ordinary validation errors.
            self.close()
            raise
        finally:
            if auxiliary_handle.value:
                self._library.generativeqc_system_destroy(auxiliary_handle)
            for handle in system_handles:
                self._library.generativeqc_system_destroy(handle)

    def _dispatch_native_prepare(
        self,
        *,
        calculator: Calculator,
        handle_array: typing.Any,
        count: int,
        method: _native.MethodDescriptor,
        flags: int,
        native_name: str | None,
        native_graph: typing.Any,
        host_resources: HostResources | None,
        host_hessian_budget: tuple[int, int] | None,
        _cold_rks_fock: _native.RksColdFockOptions | None,
    ) -> typing.Any:
        """Invoke the backend- and resource-specific C ABI batch preparation entry point."""
        if calculator._compiled_user_xc is not None:
            return calculator._compiled_user_xc._prepare(
                self._library,
                self._context,
                handle_array,
                count,
                method,
                flags,
                ctypes.byref(self._batch),
                cuda=calculator._device_name == "cuda",
            )
        cpu_direct_host_budget = None
        if self._cpu_direct_host_plan:
            from generative_compiler.common.resources import MAX_BYTES

            cpu_direct_host_budget = (
                self.resource_plan.budget.limits().get("host", MAX_BYTES),
                _native.PROPERTY_ENERGY
                | (_native.PROPERTY_FORCES if self._cpu_direct_host_force_plan else 0),
            )
        if self._cuda_ks_host_plan:
            from generative_compiler.common.resources import MAX_BYTES

            if native_name is not None:
                raise NotImplementedError(
                    "shared CUDA KS host resources do not admit named KS descriptors"
                )
            prepare_host_v2 = getattr(
                self._library,
                "generativeqc_internal_ks_batch_prepare_with_host_device_v2",
                None,
            )
            prepare_host_v1 = getattr(
                self._library,
                "generativeqc_internal_ks_batch_prepare_with_host_device_v1",
                None,
            )
            if prepare_host_v2 is None and self._cuda_ks_host_force_plan:
                raise NotImplementedError(
                    "native shared CUDA KS force host preparation is unavailable"
                )
            prepare_host = prepare_host_v2 or prepare_host_v1
            if prepare_host is None:
                raise NotImplementedError(
                    "native shared CUDA KS host preparation is unavailable"
                )
            prepare_host.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.c_uint32,
                ctypes.POINTER(_native.MethodDescriptor),
                ctypes.c_uint32,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_uint64,
            ]
            if prepare_host_v2 is not None:
                prepare_host.argtypes.extend(
                    [ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p)]
                )
            else:
                prepare_host.argtypes.append(ctypes.POINTER(ctypes.c_void_p))
            prepare_host.restype = ctypes.c_int
            limit = self.resource_plan.budget.limits().get("host", MAX_BYTES)
            with host_resources._borrow(self._library) as shared:
                arguments = (
                    self._context,
                    handle_array,
                    count,
                    ctypes.byref(method),
                    flags,
                    self._resource_ledger.handle,
                    shared,
                    limit,
                )
                if prepare_host_v2 is not None:
                    return prepare_host(
                        *arguments,
                        int(self._cuda_ks_host_force_plan),
                        ctypes.byref(self._batch),
                    )
                return prepare_host(*arguments, ctypes.byref(self._batch))
        if native_name is not None:
            from ._named_ks import prepare_named_batch

            # The prepared lease owns the ledger after this local handle
            # closes. A caller-supplied shared pool is only borrowed.
            pool_scope = (
                HostResources(self.resource_plan.peak_bytes["host"])
                if cpu_direct_host_budget and host_resources is None
                else nullcontext(host_resources)
            )
            with (
                pool_scope as active_pool,
                (
                    active_pool._borrow(self._library)
                    if active_pool is not None
                    else nullcontext()
                ) as shared,
            ):
                return prepare_named_batch(
                    self._library,
                    self._context,
                    handle_array,
                    count,
                    method,
                    flags,
                    ctypes.byref(self._batch),
                    native_name,
                    native_graph,
                    calculator._dispersion_memory_budget_bytes,
                    resources=(
                        self._resource_ledger.handle
                        if self._resource_ledger is not None
                        else None
                    ),
                    cpu_packed_eri_maximum_bytes=calculator._cpu_packed_eri_maximum_bytes,
                    cold_rks_fock=_cold_rks_fock,
                    **(
                        {"host_hessian_budget": host_hessian_budget}
                        if host_hessian_budget is not None
                        else {}
                    ),
                    **({"host_resources": shared} if shared is not None else {}),
                    **(
                        {"cpu_direct_host_budget": cpu_direct_host_budget}
                        if cpu_direct_host_budget is not None
                        else {}
                    ),
                    **(
                        {
                            "cpu_df_host_budget": (
                                self.resource_plan.peak_bytes["host"],
                                _native.PROPERTY_ENERGY
                                | (
                                    _native.PROPERTY_FORCES
                                    if self._cpu_df_force_plan
                                    else 0
                                ),
                            )
                        }
                        if self._cpu_df_plan
                        else {}
                    ),
                )
        if _cold_rks_fock is not None:
            raise NotImplementedError("cold RKS Fock damping requires named native KS")
        if self._cpu_hf_host_plan:
            from generative_compiler.common.resources import MAX_BYTES

            prepare_hf_host = getattr(
                self._library,
                "generativeqc_batch_prepare_with_host_resources_v1",
                None,
            )
            if prepare_hf_host is None:
                raise NotImplementedError(
                    "native CPU HF shared host preparation is unavailable"
                )
            prepare_hf_host.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.c_uint32,
                ctypes.POINTER(_native.MethodDescriptor),
                ctypes.c_uint32,
                ctypes.c_void_p,
                ctypes.c_uint64,
                ctypes.POINTER(ctypes.c_void_p),
            ]
            prepare_hf_host.restype = ctypes.c_int
            limit = self.resource_plan.budget.limits().get("host", MAX_BYTES)
            pool_scope = (
                HostResources(self.resource_plan.peak_bytes["host"])
                if host_resources is None
                else nullcontext(host_resources)
            )
            with (
                pool_scope as active_pool,
                active_pool._borrow(self._library) as shared,
            ):
                return prepare_hf_host(
                    self._context,
                    handle_array,
                    count,
                    ctypes.byref(method),
                    flags,
                    shared,
                    limit,
                    ctypes.byref(self._batch),
                )
        if self._resource_prepare is not None:
            return self._resource_prepare(
                self._context,
                handle_array,
                count,
                ctypes.byref(method),
                flags,
                self._resource_ledger.handle,
                ctypes.byref(self._batch),
            )
        return self._library.generativeqc_batch_prepare(
            self._context,
            handle_array,
            count,
            ctypes.byref(method),
            flags,
            ctypes.byref(self._batch),
        )

    def _attach_batch_dispersion(
        self,
        *,
        calculator: Calculator,
        native_name: str | None,
        native_graph: typing.Any,
        dispersion_request: typing.Any,
    ) -> None:
        """Bind native or Python D3/D4/r2SCAN-3c correction owners and verify ResourcePlan parity."""
        if native_name is not None and (
            calculator._dispersion_method_ir is not None
            or (dispersion_request is not None and calculator._device_name == "cpu")
        ):
            from generativeqc_compiler.method import DispersionCorrectionPrimitive

            if native_graph is not None and any(
                isinstance(node, DispersionCorrectionPrimitive)
                for node in native_graph.primitives
            ):
                from ._named_ks import NativeKsDispersion

                self._native_dispersion = NativeKsDispersion(self, native_graph)
                self._intrinsic_dispersion_energy = True
        elif (
            native_name is not None
            and self._intrinsic_dispersion_energy
            and calculator._ks_options is not None
            and hasattr(self._library, "generativeqc_ks_batch_dispersion_result_v1")
        ):
            # Intrinsic native PBE-D4 owns its D4 evaluation inside the C++
            # batch and subtracts the D4 gradient from native analytic forces;
            # borrow its native receipt instead of spawning a duplicate
            # Python D4CorrectionBatch and double-subtracting the gradient.
            from ._named_ks import NativeKsDispersion

            self._native_dispersion = NativeKsDispersion(
                self, calculator._ks_options.method_ir
            )
        if (
            calculator._dispersion_method_ir is not None
            and self._native_dispersion is None
        ):
            from generativeqc_compiler.method import (
                D4Spec,
                DispersionCorrectionPrimitive,
                GeometricCounterpoisePrimitive,
            )

            from .dispersion import (
                D3CorrectionBatch,
                D4CorrectionBatch,
                R2SCAN3CCorrectionBatch,
            )

            graph = calculator._dispersion_method_ir
            correction_nodes = tuple(
                node
                for node in graph.primitives
                if isinstance(node, DispersionCorrectionPrimitive)
            )
            if not correction_nodes:
                return
            gcp_nodes = tuple(
                node
                for node in graph.primitives
                if isinstance(node, GeometricCounterpoisePrimitive)
            )
            correction = correction_nodes[0].specification
            if isinstance(correction, D4Spec):
                d4_systems = [
                    (
                        self._atomic_numbers[index],
                        [atom.position for atom in atoms],
                        self._charges[index],
                    )
                    for index, atoms in enumerate(self._systems)
                ]
                if gcp_nodes:
                    if len(gcp_nodes) != 1:
                        raise RuntimeError(
                            "D4 composite execution requires exactly one gCP primitive"
                        )
                    self._dispersion_batch = R2SCAN3CCorrectionBatch(
                        graph,
                        d4_systems,
                        device=calculator._device_name,
                        device_id=calculator._device_id,
                        maximum_bytes=calculator._dispersion_memory_budget_bytes,
                    )
                else:
                    self._dispersion_batch = D4CorrectionBatch(
                        graph,
                        d4_systems,
                        device=calculator._device_name,
                        device_id=calculator._device_id,
                        maximum_bytes=calculator._dispersion_memory_budget_bytes,
                    )
            else:
                self._dispersion_batch = D3CorrectionBatch(
                    graph,
                    [
                        (
                            self._atomic_numbers[index],
                            [atom.position for atom in atoms],
                        )
                        for index, atoms in enumerate(self._systems)
                    ],
                    device=calculator._device_name,
                    device_id=calculator._device_id,
                    maximum_bytes=calculator._dispersion_memory_budget_bytes,
                )
        if self.resource_plan is not None and dispersion_request is not None:
            selected = dict(self.resource_plan.selections)[dispersion_request.name]
            candidate = next(
                candidate
                for candidate in dispersion_request.candidates
                if candidate.name == selected
            )
            planned = dict(candidate.decisions)
            diagnostic = self.dispersion_diagnostic
            from .dispersion import R2SCAN3CRuntimeDiagnostic

            if isinstance(diagnostic, R2SCAN3CRuntimeDiagnostic):
                # The D4 sub-plan has an exact typed receipt; gCP's native
                # allocations are charged by the same device ledger.
                diagnostic = diagnostic.d4
            actual = {
                "plan_host_bytes": diagnostic.plan_host_bytes,
                "execution_host_bytes": diagnostic.execution_host_bytes,
                "device_bytes": diagnostic.device_bytes,
                "table_bytes": diagnostic.table_bytes,
                "workspace_bytes": diagnostic.workspace_bytes,
            }
            expected = {key: int(planned[key]) for key in actual}
            if actual != expected:
                raise RuntimeError(
                    "prepared dispersion resource inventory differs from the global ResourcePlan"
                )

    @property
    def system_count(self) -> int:
        """Return the number of systems in the open native batch."""
        self._ensure_open()
        return int(self._library.generativeqc_batch_get_system_count(self._batch))

    @classmethod
    def _from_native_precision_auditor(
        cls,
        source: PreparedBatch,
        batch: ctypes.c_void_p,
        index: int,
        atoms: Sequence[Atom],
        *,
        audit_role: int,
        audit_tolerances: tuple[float, float, float],
    ) -> PreparedBatch:
        """Wrap one native auditor while borrowing the candidate context.

        The native recipe owns the method plan and moved geometry. This wrapper
        supplies only the existing result translation and seed-history surface;
        its close destroys the auditor batch but never the borrowed context.
        """
        if (
            source._batch.value
            or not source._context.value
            or source._progressive_native_handles_owned
            or not batch.value
        ):
            raise ValueError(
                "native auditor requires a suspended live candidate context"
            )
        if not 0 <= index < len(source._systems):
            raise IndexError("native auditor item is outside the candidate fleet")
        owner = cls.__new__(cls)
        owner.__dict__.update(source.__dict__)
        owner._batch = ctypes.c_void_p(batch.value)
        owner._context = ctypes.c_void_p(source._context.value)
        owner._owns_context = False
        owner._progressive_native_handles_owned = False
        owner._native_context_borrow = source
        owner._closed = False
        owner._native_audit_seed_descriptor = (audit_role, audit_tolerances)
        owner._systems = (tuple(atoms),)
        owner._charges = (source._charges[index],)
        owner._multiplicities = (source._multiplicities[index],)
        owner._atom_counts = (len(atoms),)
        owner._atomic_numbers = (tuple(atom.atomic_number for atom in atoms),)
        owner._basis_metadata = (deepcopy(source._basis_metadata[index]),)
        owner._warm_state = WarmStartState(
            1,
            enabled=source._warm_state.enabled,
            updates=source._warm_state.updates,
        )
        owner.resource_plan = None
        owner.resource_diagnostics = None
        owner._resource_ledger = None
        owner._resource_prepare = None
        owner._resource_request_cache = None
        owner._fixed_ks_resource_replay = None
        owner._last_statuses = None
        owner._planned_properties = frozenset(("energy", "forces"))
        owner._packed_force_plan = False
        owner._dense_force_plan = False
        owner._cpu_df_plan = False
        owner._cpu_df_force_plan = False
        owner._cpu_direct_host_plan = False
        owner._cpu_direct_host_force_plan = False
        owner._cpu_hf_host_plan = False
        owner._cuda_ks_host_plan = False
        owner._cuda_ks_host_force_plan = False
        owner._cpu_native_energy_plan = False
        owner._output_aware_cpu_forces = False
        owner._host_hessian_workspace_bytes = None
        owner._hessian_request = None
        owner._native_dispersion = None
        owner._intrinsic_dispersion_energy = False
        owner._dispersion_batch = None
        owner._stationary_cuda_execution = None
        owner._snapshot_grid_cache = None
        return owner

    @property
    def atomic_numbers(self) -> tuple[tuple[int, ...], ...]:
        """Return the prepared atomic numbers grouped in batch order."""
        return self._atomic_numbers

    @property
    def charges(self) -> tuple[int, ...]:
        """Charges retained by this fixed-topology native plan."""

        return self._charges

    @property
    def multiplicities(self) -> tuple[int, ...]:
        """Spin multiplicities retained by this fixed-topology native plan."""

        return self._multiplicities

    @property
    def basis_metadata(self) -> typing.Any:
        """Detached resolved provenance/identities for benchmark and result records."""
        return deepcopy(self._basis_metadata)

    @property
    def dispersion_diagnostic(self) -> typing.Any:
        """Return current native or compatibility correction-owner diagnostics."""
        self._ensure_open()
        if self._native_dispersion is not None:
            return self._native_dispersion.diagnostic()
        return (
            None
            if self._dispersion_batch is None
            else self._dispersion_batch.diagnostic()
        )

    @property
    def ks_transport_diagnostics(self) -> tuple[KsTransportDiagnostic | None, ...]:
        """Input-ordered cumulative CUDA KS movement snapshots."""
        self._ensure_open()
        return tuple(
            read_ks_transport_diagnostic(self._library, self._batch, index)
            for index in range(self.system_count)
        )

    def _ensure_open(self) -> None:
        if not self._batch.value:
            raise RuntimeError("prepared batch is closed")

    def _stationary_cuda_target(self) -> typing.Any:
        """Resolve the native execution target without discovering a compiler."""
        from generative_compiler.common.cuda_target import cuda_target_info

        from .profiles import probe_device

        device = probe_device(self._library, self._calculator._device_id)["device"]
        self._stationary_cuda_device_name = device["name"]
        return cuda_target_info(f"sm_{device['major']}{device['minor']}")

    def _stationary_cuda_compiler(self) -> typing.Any:
        """Lazily bind the generated-force compiler to this native device."""
        compiler = getattr(self, "_c2_stationary_compiler", None)
        if compiler is not None:
            return compiler
        from generative_compiler.common.cuda_adapter import CudaCompilerAdapter
        from generative_compiler.common.cuda_target import cuda_target_info

        from .profiles import find_nvcc, probe_device

        nvcc = find_nvcc()
        if nvcc is None:
            raise NotImplementedError(
                "public CUDA DFT forces require NVCC; set CUDACXX or CUDA_PATH"
            )
        device = probe_device(self._library, self._calculator._device_id)["device"]
        target = cuda_target_info(f"sm_{device['major']}{device['minor']}")
        compiler = CudaCompilerAdapter(Path(nvcc), target, compile_timeout=600)
        self._c2_stationary_compiler = compiler
        return compiler

    def _public_dft_cuda_force(
        self,
        index: typing.Any,
        atoms: typing.Any,
        *,
        tile_points: int | None = None,
    ) -> typing.Any:
        """Evaluate the bounded CUDA compatibility force for explicit diagnostics.

        Public ``PreparedBatch.execute`` dispatches CUDA DFT forces exclusively
        to the native prepared runtime and never calls this method or constructs
        ``SnapshotGridCache`` / ``PreparedStationaryCudaExecution``. Qualification
        callers and schedule-trial harnesses invoke this hook explicitly to bind
        the compatibility workload and execution to a fixed tile size.
        The prepared native-force capability route is separate and does not
        consume this private entry point's request.
        """
        if tile_points is None:
            options = getattr(self._calculator, "_ks_options", None)
            tile_points = getattr(options, "force_tile_points", None)
        if tile_points is not None and (
            type(tile_points) is not int or tile_points <= 0
        ):
            raise ValueError("force tile size must be a positive integer")
        from generativeqc_compiler.dft import NativeAO
        from generativeqc_compiler.method.stationary_cuda import (
            stationary_aot_profile_for_plan,
        )
        from generativeqc_compiler.method.stationary_gradient import (
            SCF_POINT_MODEL,
            StationaryGradientPlan,
            StationaryMeanField,
        )

        from ._cuda_force_resources import ordinary_cuda_force_limits
        from ._dft_gradient import StationaryKsState
        from ._force_active_ao import (
            QUALIFIED_FORCE_ACTIVE_AO_PROFILES,
            ForceActiveAoWorkload,
            force_active_ao_policy_record,
            resolve_force_active_ao_policy,
        )
        from ._snapshot_grid_cache import SnapshotGridCache
        from ._stationary_composite_cuda import (
            PreparedCompositeStationaryCudaGradient,
            composite_stationary_aot_profile,
            requires_composite_stationary_cuda,
        )
        from ._stationary_cuda import complete_rks_cuda_gradient_diagnostic
        from ._stationary_cuda_prepared import (
            PreparedStationaryCudaExecution,
            PreparedStationaryCudaTopologyMismatch,
        )

        calculator = self._calculator
        if self._snapshot_grid_cache is None:
            self._snapshot_grid_cache = SnapshotGridCache()
        with NativeAO(
            atoms,
            basis=calculator._basis,
            representation=calculator._representation_name,
            charge=self._charges[index],
            multiplicity=self._multiplicities[index],
        ) as basis:
            state = StationaryKsState.from_native(
                self, basis, index=index, allow_budget_stationarity=True
            )
            try:
                if state._source.backend != "cuda" or (
                    "forces" not in calculator._capabilities.supported_properties
                ):
                    raise NotImplementedError(
                        "public CUDA DFT forces require a qualified CUDA owner"
                    )
                source = state._source
                composite_force = requires_composite_stationary_cuda(state)
                target = self._stationary_cuda_target()
                profiles_present = bool(QUALIFIED_FORCE_ACTIVE_AO_PROFILES)
                density_fitted = (
                    bool(getattr(source, "density_fitted", False))
                    if profiles_present
                    else calculator._density_fitting_mode
                    != _native.DENSITY_FITTING_NONE
                )
                if composite_force:
                    max_device_bytes, max_host_bytes = 1 << 30, 2 << 30
                else:
                    max_device_bytes, max_host_bytes = ordinary_cuda_force_limits(
                        basis.natom,
                        density_fitted=density_fitted,
                        hamiltonian=source.hamiltonian,
                        library=self._library,
                    )
                tile_policy = "budget-auto" if tile_points is None else "fixed"
                policy_tile_points = tile_points

                resident_provider = getattr(source, "cuda_resident_grid", None)
                resident_grid_available = callable(resident_provider)
                if (
                    profiles_present
                    and source.hamiltonian == "all-electron"
                    and resident_grid_available
                ):
                    resident_grid_available = resident_provider() is not None
                workload = ForceActiveAoWorkload(
                    architecture=target.architecture,
                    device_name=getattr(self, "_stationary_cuda_device_name", None),
                    derivative_order=(
                        2
                        if composite_force or "sigma" in state.identity.ingredients
                        else 1
                    ),
                    spin_blocks=1 if state.identity.spin == "unpolarized" else 2,
                    composition="composite" if composite_force else "ordinary",
                    hamiltonian=source.hamiltonian,
                    density_fitted=density_fitted,
                    atoms=basis.natom,
                    aos=basis.nao,
                    grid_points=len(state.grid.points),
                    tile_policy=tile_policy,
                    tile_points=policy_tile_points,
                    max_device_bytes=max_device_bytes,
                    max_host_bytes=max_host_bytes,
                    resident_grid=resident_grid_available,
                )
                decision = resolve_force_active_ao_policy(workload)

                if composite_force:
                    from ._composite_precision import (
                        composite_gradient_admission,
                        composite_gradient_precision,
                    )

                    qualification = composite_gradient_admission(
                        calculator, state, basis
                    )
                    prepared = self._stationary_cuda_execution
                    if not isinstance(
                        prepared, PreparedCompositeStationaryCudaGradient
                    ):
                        if prepared is not None:
                            prepared.close()
                        prepared = PreparedCompositeStationaryCudaGradient()
                        self._stationary_cuda_execution = prepared
                    forces, work = prepared.execute(
                        state,
                        basis,
                        compiler=(
                            None
                            if composite_stationary_aot_profile(state) is not None
                            else self._stationary_cuda_compiler()
                        ),
                        target=target,
                        cache=Path(
                            os.environ.get(
                                "GENERATIVEQC_STATIONARY_CACHE",
                                ".cache/stationary-cuda",
                            )
                        ),
                        library=Path(str(self._library._name)).resolve(),
                        tile_points=policy_tile_points,
                        max_device_bytes=max_device_bytes,
                        max_host_bytes=max_host_bytes,
                        active_ao_cutoff=decision.cutoff,
                        active_ao_cache_bytes=decision.cache_bytes,
                        active_ao_producer=decision.producer,
                        active_ao_max_active_fraction=decision.max_active_fraction,
                        **(
                            {"fp32_semilocal_geometry": True}
                            if qualification is not None
                            else {}
                        ),
                    )
                    work = dict(work)
                    if qualification is not None:
                        work["gradient_precision"] = composite_gradient_precision(
                            qualification, state.identity, work
                        )
                    work["force_active_ao_policy"] = force_active_ao_policy_record(
                        decision, work.get("active_ao_maps")
                    )
                    return forces, work

                prepared = self._stationary_cuda_execution
                if not isinstance(prepared, PreparedStationaryCudaExecution):
                    if prepared is not None:
                        prepared.close()
                    prepared = PreparedStationaryCudaExecution()
                    self._stationary_cuda_execution = prepared
                native_library = Path(str(self._library._name)).resolve()
                all_electron = source.hamiltonian == "all-electron"
                # A point code alone does not identify an exchange composition.
                # Use the actual plan and spin; the loader remains responsible
                # for domain/target/precision/binary admission and fails closed.
                packaged = (
                    all_electron
                    and stationary_aot_profile_for_plan(
                        int(source.metadata[6]),
                        state.identity.spin,
                        StationaryGradientPlan(
                            source.method_ir, StationaryMeanField(SCF_POINT_MODEL)
                        ),
                    )
                    is not None
                )
                kwargs = {
                    "tile_points": policy_tile_points,
                    "compiler": (
                        None if packaged else self._stationary_cuda_compiler()
                    ),
                    "target": target,
                    "cache": Path(
                        os.environ.get(
                            "GENERATIVEQC_STATIONARY_CACHE", ".cache/stationary-cuda"
                        )
                    ),
                    "aot_directory": native_library.parent if packaged else None,
                    "native_grid_library": native_library,
                    "max_device_bytes": max_device_bytes,
                    "max_host_bytes": max_host_bytes,
                    "resident_ao_cutoff": decision.cutoff,
                    "resident_ao_cache_bytes": decision.cache_bytes,
                    "resident_ao_producer": decision.producer,
                    "resident_ao_max_active_fraction": decision.max_active_fraction,
                    "max_grid_points": None,
                    "max_grid_pair_visits": None,
                }
                from ._df_precision import (
                    fitted_gradient_admission,
                    fitted_gradient_precision,
                )

                qualification = fitted_gradient_admission(calculator, state, basis)
                if qualification is not None:
                    kwargs["fp32_semilocal_geometry"] = True
                try:
                    result = complete_rks_cuda_gradient_diagnostic(
                        state, basis, prepared=prepared, **kwargs
                    )
                except PreparedStationaryCudaTopologyMismatch:
                    prepared.close()
                    prepared = PreparedStationaryCudaExecution()
                    self._stationary_cuda_execution = prepared
                    result = complete_rks_cuda_gradient_diagnostic(
                        state, basis, prepared=prepared, **kwargs
                    )
                work = dict(result.work)
                if qualification is not None:
                    work["gradient_precision"] = fitted_gradient_precision(
                        qualification, result
                    )
                selection = work.get("resident_ao_selection")
                map_work = (
                    selection.get("work") if isinstance(selection, dict) else None
                )
                work["force_active_ao_policy"] = force_active_ao_policy_record(
                    decision, map_work
                )
                return -np.asarray(result.gradient).copy(), work
            finally:
                state._source.close()

    def _public_dft_cpu_force(self, index: typing.Any, atoms: typing.Any) -> typing.Any:
        """Evaluate the bounded CPU compatibility force for explicit diagnostics."""
        from generativeqc_compiler.dft import NativeAO

        from ._cpu_force_resources import (
            CPU_DF_FORCE_PRIMITIVE_CAP,
            CPU_FORCE_HOST_CAP,
            CPU_MIXED_DF_INTEGRAL_TERMS,
            cpu_direct_integral_reservation,
            cpu_force_inventory,
            qualified_basis,
            qualified_direct_semilocal_context,
        )
        from ._dft_gradient import StationaryKsState
        from ._stationary_cpu import complete_rks_gradient_diagnostic
        from .ecp import resolve_ecp

        calculator = self._calculator
        ecp_force = qualified_basis(calculator._basis)
        direct_semilocal_all_electron = (
            not ecp_force and qualified_direct_semilocal_context(calculator)
        )
        from .ks import (
            cpu_stationary_all_electron_force_eligible,
            mixed_density_fitted_force_eligible,
        )

        direct_compiled_all_electron = (
            not ecp_force
            and calculator._automatic_libxc_name is None
            and calculator._ks_options is not None
            and cpu_stationary_all_electron_force_eligible(
                calculator._ks_options.method_ir,
                dispersion_method_ir=calculator._dispersion_method_ir,
            )
        )
        direct_all_electron = (
            direct_semilocal_all_electron or direct_compiled_all_electron
        )
        density_fitted_all_electron = (
            calculator._density_fitting_mode != _native.DENSITY_FITTING_NONE
            and not ecp_force
            and calculator._automatic_libxc_name is None
            and calculator._density_fitted_composite_force_eligible()
            and calculator._ks_options is not None
            and (
                (
                    calculator._ks_options.execution_plan.nonlocal_correlation is None
                    and all(
                        term.operator == "full-range"
                        for term in calculator._ks_options.execution_plan.exchange
                    )
                )
                or mixed_density_fitted_force_eligible(
                    calculator._ks_options.method_ir, backend="cpu"
                )
            )
        )
        if calculator._device_name != "cpu" or not (
            ecp_force or direct_all_electron or density_fitted_all_electron
        ):
            raise NotImplementedError(
                "public CPU forces require a qualified ECP or all-electron owner"
            )
        with NativeAO(
            atoms,
            basis=calculator._basis,
            representation=calculator._representation_name,
            charge=self._charges[index],
            multiplicity=self._multiplicities[index],
        ) as basis:
            grid = calculator._ks_options.grid
            atomic_numbers = tuple(atom.atomic_number for atom in atoms)
            grid_points = grid.point_count(atomic_numbers)
            if calculator._ks_options.has_separate_nonlocal_grid:
                nonlocal_grid = calculator._ks_options.nonlocal_grid
                assert nonlocal_grid is not None
                grid_points += nonlocal_grid.point_count(atomic_numbers)
            cores, terms = (), ()
            if ecp_force:
                cores, terms = resolve_ecp(calculator._basis, atoms)
            inventory = cpu_force_inventory(
                basis,
                grid_points=grid_points,
                ecp_terms=len(terms),
                native_fitted_integrals=density_fitted_all_electron,
                integral_terms=(
                    CPU_MIXED_DF_INTEGRAL_TERMS
                    if density_fitted_all_electron
                    and calculator._ks_options.has_range_exchange
                    else 32
                ),
                range_exchange_sources=(
                    1
                    if density_fitted_all_electron
                    and calculator._ks_options.has_range_exchange
                    else sum(
                        term.operator in ("short-range", "long-range")
                        for term in calculator._ks_options.execution_plan.exchange
                    )
                ),
                nonlocal_correlation=(
                    getattr(
                        getattr(calculator._ks_options, "execution_plan", None),
                        "nonlocal_correlation",
                        None,
                    )
                    is not None
                ),
                library=self._library,
            )
            if sum(inventory.values()) > CPU_FORCE_HOST_CAP:
                raise ValueError("CPU force additional-host byte budget exceeded")
            # Reject before exporting the live SCF/grid snapshot. The consumer
            # repeats admission using the actual exported shape and provider.
            # Prepared XC leaves use the live native grid; only a declined
            # leaf needs to materialize the bounded compatibility view.
            state = StationaryKsState.from_native(
                self, basis, index=index, defer_cpu_grid_wire=True
            )
            try:
                if state._source.backend != "cpu":
                    raise NotImplementedError(
                        "public CPU forces require a qualified CPU owner"
                    )
                expected_hamiltonian = (
                    "scalar-semilocal-ecp" if any(cores) else "all-electron"
                )
                if state._source.hamiltonian != expected_hamiltonian:
                    raise ValueError("public CPU force Hamiltonian identity mismatch")
                # Only the live snapshot can quote its prepared Direct owner.
                # Refuse this combined bound before any derivative provider runs.
                _, direct_bytes = cpu_direct_integral_reservation(
                    state._source, basis.natom
                )
                if direct_bytes:
                    inventory["direct_integral_sources"] = direct_bytes
                    if sum(inventory.values()) > CPU_FORCE_HOST_CAP:
                        raise ValueError(
                            "CPU force additional-host byte budget exceeded"
                        )
                result = complete_rks_gradient_diagnostic(
                    state,
                    basis,
                    execution="native",
                    max_host_bytes=CPU_FORCE_HOST_CAP,
                    integral_terms=(
                        CPU_MIXED_DF_INTEGRAL_TERMS
                        if density_fitted_all_electron
                        and calculator._ks_options.has_range_exchange
                        else 32
                    ),
                    max_primitive_records=(
                        CPU_DF_FORCE_PRIMITIVE_CAP
                        if density_fitted_all_electron
                        else 2_000_000
                    ),
                    cache=Path(
                        os.environ.get(
                            "GENERATIVEQC_STATIONARY_CACHE", ".cache/stationary-cpu"
                        )
                    ),
                )
                work = dict(result.work)
                if ecp_force:
                    work["ecp_provider"] = "checked-native-cpu-two-grid-v1"
                else:
                    work["hamiltonian_provider"] = "checked-native-cpu-all-electron-v1"
                # The live source can add a route-specific reservation after
                # snapshot binding; keep the inventory actually admitted.
                work.setdefault("host_inventory", inventory)
                return -np.asarray(result.gradient).copy(), work
            finally:
                state._source.close()

    def _native_dft_force_eligible(self, index: int | None = None) -> bool:
        """Use only the native *prepared* item capability for force routing.

        This deliberately does not duplicate PBE/PBE0, CPU/DF, spin, ECP, or
        MethodIR admission predicates in Python. A current native query may
        decline force admission; a missing query cannot make that decision.
        ``index=None`` queries the complete fleet; a slot queries only that
        immutable prepared system, without repeating qualification in Python.
        """
        query = getattr(
            self._library, "generativeqc_ks_batch_supported_properties_v1", None
        )
        if query is None:
            raise NotImplementedError(
                "native library lacks the prepared KS batch property query"
            )
        query.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        query.restype = ctypes.c_int
        indices = range(len(self._systems)) if index is None else (index,)
        for slot in indices:
            properties = ctypes.c_uint32()
            status = query(self._batch, slot, ctypes.byref(properties))
            if status == _native.STATUS_NOT_IMPLEMENTED:
                return False
            _native.check(self._library, status, context=self._context)
            if not properties.value & _native.PROPERTY_FORCES:
                return False
        return True

    def _resource_replay_inputs(self) -> typing.Any:
        """Snapshot planning inputs beyond the execute-time model signature.

        Atom records and their enclosing tuples are immutable. Effective KS
        options get a value snapshot, including any batch-local profile choice.
        Keep the complete environment: native inventory queries may consume
        controls that Python does not know about. A change triggers ordinary
        request validation, so unrelated environment changes remain harmless.
        This is local to the retained native owner, never a process-wide cache.
        """
        calculator = self._calculator
        return (
            calculator._library,
            calculator._device_name,
            calculator._device_id,
            calculator._method_name,
            calculator._representation_name,
            calculator._cpu_packed_eri_maximum_bytes,
            calculator._capabilities.supported_properties,
            self._systems,
            self._charges,
            self._multiplicities,
            # execute's model signature already serializes these exact options.
            # A separately selected profile still needs its own value snapshot.
            None
            if self._effective_ks_options is calculator._ks_options
            else self._effective_ks_options.to_payload(),
            frozenset(self._planned_properties or ()),
            dict(os.environ),
        )

    def _execution_resource_request(self, properties: frozenset[str]) -> typing.Any:
        """Validate replay capacity; rebudget optional CPU force scratch.

        ``execute`` has already checked the scientific model and initial-guess
        identity. Native CUDA D4 and selected native CPU plans may reuse their
        immutable prepared request; other paths keep full reconstruction.
        External plans still undergo full validation before native preparation.
        """
        calculator = self._calculator
        if self._periodic_cells is not None:
            from ._resources_periodic import periodic_resource_request

            expected = periodic_resource_request(
                calculator,
                self._periodic_cells,
                properties=self._planned_properties,
            )
            if expected != next(
                request
                for request in self.resource_plan.requests
                if request.name == expected.name
            ):
                raise ValueError(
                    f"{expected.name.upper()} resource inputs or execution schedule changed after preparation"
                )
            if properties <= frozenset(expected.identity.observables):
                return expected, self.resource_plan
            from .resources_planning import plan_resources

            current = periodic_resource_request(
                calculator,
                self._periodic_cells,
                properties=properties,
            )
            execution_plan = plan_resources(
                (current,),
                self.resource_plan.budget,
                library=self._library,
            )
            execution_plan.require_feasible()
            return current, execution_plan
        options = {
            "charges": self._charges,
            "multiplicities": self._multiplicities,
            "ks_options": self._effective_ks_options,
        }
        replay = self._fixed_ks_resource_replay
        inputs = self._resource_replay_inputs() if replay is not None else None
        expected = (
            replay[1]
            if replay is not None and inputs == replay[0]
            else calculator._resource_request(
                self._systems,
                **options,
                properties=self._planned_properties,
                _allow_native_dense_forces=self._allow_native_dense_force_replay,
            )
        )
        if expected != next(
            request
            for request in self.resource_plan.requests
            if request.name == expected.name
        ):
            raise ValueError(
                f"{expected.name.upper()} resource inputs or execution schedule changed after preparation"
            )
        if replay is not None:
            self._fixed_ks_resource_replay = (inputs, expected)
        if (
            self._packed_force_plan
            or self._dense_force_plan
            or self._cpu_df_plan
            or not self._output_aware_cpu_forces
        ) and properties <= frozenset(expected.identity.observables):
            return expected, self.resource_plan
        if expected.identity.backend == "cuda" and (
            self._native_dispersion is not None
            or calculator._cuda_split_hybrid_stationary is not None
            or calculator._cuda_direct_hybrid_energy_plan
            or calculator._cuda_pbe_range_stationary
            or calculator._cuda_gqc_rxn3c_stationary
        ):
            raise NotImplementedError(
                "CUDA KS energy-only resource plans cannot replay forces; "
                "prepare a new batch with qualified force capacity"
            )
        candidate = self.resource_plan
        # A fleet prepared against an energy-only envelope did not have to
        # pass the native force admission check. Keep its existing upgrade
        # policy and require the conservative derivative reservation.
        current = calculator._resource_request(
            self._systems,
            **options,
            properties=properties,
            _allow_native_dense_forces=False,
        )
        if current != expected:
            # Preserve provider selections, phases, other owners and the budget.
            # A wider native force domain must not replay an energy-only plan;
            # its resource owner still has to admit the requested derivatives.
            candidate = replace(
                self.resource_plan,
                requests=tuple(
                    current if request.name == current.name else request
                    for request in self.resource_plan.requests
                ),
                status="infeasible",
                diagnostic="requested CPU forces exceed the prepared resource budget",
            )
            from .resources_planning import revalidate_resource_plan

            candidate = revalidate_resource_plan(candidate, library=self._library)
            candidate.require_feasible()
            if current.identity.backend == "cpu" and current.name == "ks":
                from .resources_ks import selected_cpu_ao_cache_bytes

                prepared_cache = selected_cpu_ao_cache_bytes(self.resource_plan)
                requested_cache = selected_cpu_ao_cache_bytes(candidate)
                if prepared_cache is not None and requested_cache != prepared_cache:
                    raise MemoryError(
                        "requested CPU forces change the prepared AO cache allowance; "
                        "prepare a new batch for both properties"
                    )
        return current, candidate

    def _item_failure_detail(self, index: int) -> str | None:
        """Copy the native detail, if published, from the current replay."""
        getter = self._library.generativeqc_batch_get_item_failure_detail_v1
        size = ctypes.c_size_t()
        required = ctypes.byref(size)
        status = getter(self._batch, index, None, 0, required)
        if status == _native.STATUS_NOT_IMPLEMENTED:
            return None
        _native.check(self._library, status)
        capacity = size.value
        buffer = ctypes.create_string_buffer(capacity)
        _native.check(
            self._library, getter(self._batch, index, buffer, capacity, required)
        )
        return buffer.value.decode("utf-8", errors="replace") or None

    def _gfn2_scc_state_diagnostic(self, index: int) -> dict[str, typing.Any] | None:
        """Read narrow GFN2 SCC state-reuse vs workspace-reuse provenance."""
        if self._calculator._method != _native.METHOD_GFN2_XTB:
            return None
        getter = getattr(
            self._library, "generativeqc_internal_batch_get_gfn2_scc_state_v1", None
        )
        if getter is None:
            return None
        getter.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_size_t,
        ]
        getter.restype = ctypes.c_int
        values = (ctypes.c_uint32 * 4)()
        status = getter(self._batch, index, values, 4)
        if status == _native.STATUS_NOT_IMPLEMENTED:
            return None
        _native.check(self._library, status)
        disposition_code = int(values[3])
        disposition = (
            _GFN2_SCC_DISPOSITION_NAMES[disposition_code]
            if 0 <= disposition_code < len(_GFN2_SCC_DISPOSITION_NAMES)
            else f"unknown_{disposition_code}"
        )
        return {
            "workspace_reused": bool(values[0]),
            "warm_scc_state_used": bool(values[1]),
            "warm_scc_fallback": bool(values[2]),
            "disposition": disposition,
        }

    def execute(
        self,
        coordinates: Sequence[Sequence[Sequence[float]] | np.ndarray | None]
        | None = None,
        *,
        strict: bool = False,
        properties: Iterable[str] | None = None,
    ) -> BatchResult:
        """Replay the fleet, optionally omitting analytic forces.

        Each supplied coordinate array must be real and have shape
        ``(natoms, 3)``. Atom-count and nonfinite-coordinate errors retain the
        native per-item failure contract; malformed layouts fail before replay.

        RCCSD retains its energy-only default; request
        ``properties=("energy", "forces")`` explicitly for its qualified force
        domain. Direct all-electron CPU LDA/PBE also defaults to energy only.
        Other methods default to their supported properties. Energy-only
        execution returns ``forces=None``.
        Output selection does not change the prepared model or warm snapshot;
        a later force replay rebuilds response caches when necessary. Resource
        plans revalidate newly requested force capacity before replay;
        conservative derivative reservations survive energy-only replays.
        Generated force failures retain the original exception type and detail
        in the failed item's ``status_message``, including in strict mode.
        DFT force routing uses each native prepared item's capability.
        On CPU, one item's force refusal does not revoke a prepared neighbor's
        native admission. On CUDA, qualified items keep native force execution
        even when a neighbor needs the compatibility consumer. An incomplete
        native routing ABI fails before replay rather than downgrading the fleet.

        Coordinates use Bohr. This call is synchronous and must not race another
        operation on this plan. ``strict=False`` preserves input-ordered item
        statuses; failed-item forces are None and their scalar energy is not a
        usable result. ``strict=True`` raises after any failed item, without
        rolling back successful neighbors' warm-state updates. Whole-call and
        diagnostic-query errors raise in either mode. Result storage outlives
        the plan. See :ref:`python-batch-errors`."""
        self._ensure_open()
        from .initial_guess import read_initial_guess_diagnostic

        if properties is None and (
            self._host_hessian_workspace_bytes is not None
            or self._cpu_hybrid_energy_plan
        ):
            properties = ("energy",)
        elif properties is None and self._cuda_ks_host_plan:
            properties = (
                ("energy", "forces") if self._cuda_ks_host_force_plan else ("energy",)
            )
        if (
            properties is None
            and self.resource_plan is not None
            and self._calculator._cpu_packed_eri_maximum_bytes
        ):
            properties = (
                ("energy", "forces") if self._packed_force_plan else ("energy",)
            )
        if properties is None and self._periodic_cells is not None:
            periodic_props = (
                self._calculator._capabilities.periodic.supported_properties
            )
            properties = (
                ("energy", "forces") if "forces" in periodic_props else ("energy",)
            )
        if properties is None:
            properties = self._calculator._default_properties(
                batch=True,
                native_forces=(
                    self._calculator._capabilities.family == "density_functional"
                    and self._native_dft_force_eligible()
                ),
            )
        if isinstance(properties, (str, bytes)):
            raise TypeError("properties must be an iterable of property names")
        try:
            requested = frozenset(properties)
        except TypeError as error:
            raise TypeError(
                "properties must contain hashable property names"
            ) from error
        if "energy" not in requested:
            raise ValueError("properties must include 'energy'")
        if self._periodic_cells is not None:
            periodic_caps = self._calculator._capabilities.periodic
            unadmitted = requested - periodic_caps.supported_properties
            if unadmitted:
                names = ", ".join(sorted(unadmitted))
                raise NotImplementedError(
                    f"periodic {self._calculator._method_name!r} PreparedBatch "
                    f"does not yet admit properties: {names}"
                )
        known_properties = (
            {"energy", "forces", "stress"}
            if self._periodic_cells is not None
            else {"energy", "forces"}
        )
        unknown = requested - known_properties
        if unknown:
            names = ", ".join(sorted(repr(name) for name in unknown))
            raise ValueError(f"unsupported properties: {names}")
        effective_supported = (
            self._calculator._capabilities.supported_properties
            | self._calculator._capabilities.periodic.supported_properties
            if self._periodic_cells is not None
            else self._calculator._capabilities.supported_properties
        )
        unsupported = requested - effective_supported
        compute_forces = "forces" in requested
        compute_stress = "stress" in requested
        if (
            compute_forces
            and self._cuda_ks_host_plan
            and not self._cuda_ks_host_force_plan
        ):
            raise NotImplementedError(
                "force replay is outside the admitted CUDA KS host budget"
            )
        if (
            compute_forces
            and self.resource_plan is not None
            and self._calculator._cpu_packed_eri_maximum_bytes
            and not self._packed_force_plan
        ):
            raise NotImplementedError(
                "packed ERI energy-only plans cannot replay forces; prepare with an explicit force plan"
            )
        if (
            compute_forces
            and self._cpu_direct_host_plan
            and not self._cpu_direct_host_force_plan
        ):
            raise NotImplementedError(
                "energy-only resource plans cannot replay forces outside the admitted Direct CPU KS host budget"
            )
        if compute_forces and self._cpu_hybrid_energy_plan:
            raise NotImplementedError(
                "Direct CPU native energy-only resource plans cannot replay forces"
            )
        if compute_forces and self._host_hessian_workspace_bytes is not None:
            raise NotImplementedError(
                "force replay is outside the admitted CPU Hessian host budget"
            )
        if compute_forces and self._cpu_df_plan and not self._cpu_df_force_plan:
            raise NotImplementedError("CPU DF KS host resource plans cover energy only")
        if compute_forces and not self._ks_export:
            raise ValueError("forces require ks_export=True")
        public_dft_forces = (
            compute_forces
            and self._calculator._capabilities.family == "density_functional"
        )
        if self._calculator._initial_guess != self._initial_guess_spec:
            raise RuntimeError("preliminary SCF policy changed; prepare a new batch")
        if self._calculator._model_signature() != self._model_signature:
            raise RuntimeError(
                "prepared basis/model identity changed; prepare a new batch before reusing densities or Fock/DIIS state"
            )
        count = len(self._systems)
        native_dft_forces = tuple(
            public_dft_forces and self._native_dft_force_eligible(index)
            for index in range(count)
        )
        if (
            compute_forces
            and self._cuda_ks_host_force_plan
            and not all(native_dft_forces)
        ):
            raise NotImplementedError(
                "shared CUDA KS force plans require native force support for every item"
            )
        if compute_forces and self._packed_force_plan and not all(native_dft_forces):
            raise NotImplementedError(
                "packed force plans cannot replay with compatibility derivatives"
            )
        if compute_forces and self._dense_force_plan and not all(native_dft_forces):
            raise NotImplementedError(
                "native dense force budgets cannot fund compatibility derivatives"
            )
        if compute_forces and self._cpu_df_force_plan and not all(native_dft_forces):
            raise NotImplementedError(
                "CPU DF force budgets cannot fund compatibility derivatives"
            )
        if (
            public_dft_forces
            and self._calculator._device_name == "cuda"
            and not all(native_dft_forces)
        ):
            from .ks import find_host_range_point

            # Automatic CUDA force admission belongs to the shared native
            # owner. An unbuilt or unsupported neighbor cannot invoke the
            # historical Python stationary/JIT compatibility path.
            if (
                self._calculator._automatic_libxc_name is not None
                or find_host_range_point(self._effective_ks_options.execution_plan)
                is not None
            ):
                raise NotImplementedError(
                    "automatic CUDA forces require a packaged native stationary "
                    "profile and an admitted all-electron FP64 basis/context for every item"
                )
        # A force-only metadata mismatch may be resolved by the prepared owner.
        # Both CPU and CUDA report unqualified force items per slot without
        # falling back to a Python compatibility controller.
        prepared_force_support = any(native_dft_forces)
        if unsupported and not (
            unsupported == {"forces"} and public_dft_forces and prepared_force_support
        ):
            raise ValueError(
                self._calculator._unsupported_properties_message(unsupported)
            )
        # Public CPU and CUDA DFT force requests go directly to the prepared
        # native runtime, including refused items. Per-slot status and
        # source-complete publication must not be replaced by derivatives over
        # a Python-exported final state or implicit runtime compilation.
        if (
            self._calculator._compiled_user_xc is not None
            and self._calculator._device_name == "cuda"
            and public_dft_forces
            and not all(native_dft_forces)
        ):
            raise NotImplementedError(
                "prepared user XC item lacks native analytic forces; "
                "CUDA requires a matching packaged stationary consumer and an admitted grid/basis"
            )
        execute_native = self._library.generativeqc_batch_execute
        native_compute_forces = (compute_forces,) * count
        if (
            self._hessian_request is not None
            and self._hessian_request.identity.backend == "cuda"
            and self._hessian_request.identity.observables == ("hessian",)
            and not compute_forces
            and coordinates is None
        ):
            execute_native = getattr(
                self._library,
                "generativeqc_ks_batch_execute_hessian_reference_v1",
                execute_native,
            )
        if compute_forces and self._output_aware_cpu_forces:
            # Energy-default preparation admits only value operators. Recheck
            # derivative support before a later explicit force replay; never
            # infer derivative admission from the advertised capability alone.
            for atoms in self._systems:
                self._calculator._preflight_hf_basis(atoms, compute_forces=True)
        from .checkpoint import _controls

        controls = _controls(self._calculator)
        coordinate_storage: list[np.ndarray] = []
        replay_systems = list(self._systems)
        inputs_pointer = None
        input_count = 0
        if coordinates is not None:
            if len(coordinates) != count:
                raise ValueError("coordinate list must match the prepared batch size")
            input_descriptors: list[_native.BatchInputDescriptor] = []
            for index, item in enumerate(coordinates):
                if item is None:
                    input_descriptors.append(
                        _native.BatchInputDescriptor(
                            ctypes.sizeof(_native.BatchInputDescriptor),
                            _native.ABI_VERSION,
                            None,
                            0,
                        )
                    )
                    continue
                raw = np.asarray(item)
                if np.iscomplexobj(raw):
                    raise ValueError("coordinates must be real")
                # Wrong element counts already have a native per-item failure
                # contract, including flat invalid sentinels. Reject a layout
                # here only when its count could otherwise pass native admission.
                if raw.size == 3 * self._atom_counts[index] and (
                    raw.ndim != 2 or raw.shape[1] != 3
                ):
                    raise ValueError("coordinates must have shape (natoms, 3)")
                array = np.ascontiguousarray(raw, dtype=np.float64).reshape(-1)
                coordinate_storage.append(array)
                if raw.shape == (self._atom_counts[index], 3) and np.all(
                    np.isfinite(raw)
                ):
                    replay_systems[index] = tuple(
                        Atom(
                            atom.atomic_number,
                            tuple(float(value) for value in position),
                        )
                        for atom, position in zip(
                            self._systems[index], raw, strict=True
                        )
                    )
                else:
                    # Preserve native per-item failure semantics for malformed or
                    # nonfinite payloads. Keep the prepared geometry only as the
                    # profile-selection placeholder for this invalid row; every
                    # other executable row must still be requalified.
                    replay_systems[index] = self._systems[index]
                input_descriptors.append(
                    _native.BatchInputDescriptor(
                        ctypes.sizeof(_native.BatchInputDescriptor),
                        _native.ABI_VERSION,
                        array.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                        array.size,
                    )
                )
            input_array = (_native.BatchInputDescriptor * count)(*input_descriptors)
            inputs_pointer = input_array
            input_count = count
            replay_selection = self._calculator._effective_ks_selection(
                tuple(replay_systems),
                charges=self._charges,
                multiplicities=self._multiplicities,
            )
            if replay_selection.options != self._effective_ks_options:
                raise RuntimeError(
                    "profile-selected KS execution schedule changed for replay coordinates; prepare a new batch"
                )
            if (
                self._ks_profile_selection.exact_profile_match
                and not replay_selection.exact_profile_match
            ):
                raise RuntimeError(
                    "profile-selected KS execution schedule is not qualified for replay coordinates; prepare a new batch"
                )

        force_storage = [
            (ctypes.c_double * (3 * atom_count))()
            if native_compute_forces[index]
            else None
            for index, atom_count in enumerate(self._atom_counts)
        ]
        output_array = (_native.BatchItemResultDescriptor * count)(
            *(
                _native.BatchItemResultDescriptor(
                    ctypes.sizeof(_native.BatchItemResultDescriptor),
                    _native.ABI_VERSION,
                    _native.STATUS_INVALID_ARGUMENT,
                    0.0,
                    force_storage[index],
                    len(force_storage[index]) if native_compute_forces[index] else 0,
                    0,
                    0.0,
                    0.0,
                    0,
                    _native.BACKEND_CPU_REFERENCE,
                    0,
                    0,
                    0,
                )
                for index in range(count)
            )
        )
        stress_array = (
            (_native.PeriodicStressV1 * count)(
                *(
                    _native.PeriodicStressV1(
                        ctypes.sizeof(_native.PeriodicStressV1),
                        _native.ABI_VERSION,
                    )
                    for _ in range(count)
                )
            )
            if compute_stress
            else None
        )
        execution_plan = self.resource_plan
        if compute_stress:
            exec_periodic_batch = getattr(
                self._library, "generativeqc_batch_execute_periodic_v1", None
            )
            if exec_periodic_batch is None:
                raise NotImplementedError(
                    "native library does not support periodic batch stress execution"
                )
            if execution_plan is None:
                status = exec_periodic_batch(
                    self._batch,
                    inputs_pointer,
                    input_count,
                    output_array,
                    count,
                    stress_array,
                    count,
                )
            else:
                from .resources_native import observe_method_call

                current, execution_plan = self._execution_resource_request(requested)
                status, self.resource_diagnostics = observe_method_call(
                    self._library,
                    execution_plan,
                    self._resource_ledger,
                    lambda: exec_periodic_batch(
                        self._batch,
                        inputs_pointer,
                        input_count,
                        output_array,
                        count,
                        stress_array,
                        count,
                    ),
                    owner=current.name,
                    previous=self.resource_diagnostics,
                    native_managed=self._resource_prepare is not None,
                )
        elif execution_plan is None:
            status = execute_native(
                self._batch,
                inputs_pointer,
                input_count,
                output_array,
                count,
            )
        else:
            from .resources_native import observe_method_call

            current, execution_plan = self._execution_resource_request(requested)
            status, self.resource_diagnostics = observe_method_call(
                self._library,
                execution_plan,
                self._resource_ledger,
                lambda: execute_native(
                    self._batch, inputs_pointer, input_count, output_array, count
                ),
                owner=current.name,
                previous=self.resource_diagnostics,
                native_managed=self._resource_prepare is not None,
            )
        if self.resource_diagnostics is None:
            _native.check(self._library, status)
        else:
            from .resources_native import check_resource_status

            check_resource_status(self._library, status, self.resource_diagnostics)

        correction_results = None
        if (
            self._dispersion_batch is None
            and self._native_dispersion is None
            and self._intrinsic_dispersion_energy
            and compute_forces
        ):
            from .dispersion import D4CorrectionBatch

            options = self._calculator._ks_options
            if options is None:
                raise RuntimeError(
                    "PBE-D4 force composition requires resolved KS options"
                )
            self._dispersion_batch = D4CorrectionBatch(
                options.method_ir,
                [
                    (
                        self._atomic_numbers[index],
                        [atom.position for atom in atoms],
                        self._charges[index],
                    )
                    for index, atoms in enumerate(self._systems)
                ],
                device=self._calculator._device_name,
                device_id=self._calculator._device_id,
                maximum_bytes=self._calculator._dispersion_memory_budget_bytes,
            )
        if self._dispersion_batch is not None and (
            compute_forces or not self._intrinsic_dispersion_energy
        ):
            correction_geometries = None
            if coordinates is not None:
                correction_geometries = []
                for index, output in enumerate(output_array):
                    if (
                        output.status == _native.STATUS_SUCCESS
                        and coordinates[index] is not None
                    ):
                        correction_geometries.append(
                            np.asarray(coordinates[index], dtype=np.float64).reshape(
                                self._atom_counts[index], 3
                            )
                        )
                    else:
                        # Preserve the native per-item malformed-input boundary:
                        # D3 does not inspect a coordinate update already rejected by KS.
                        correction_geometries.append(None)
            correction_results = self._dispersion_batch.execute(
                correction_geometries, gradients=compute_forces
            )

        if self.resource_diagnostics is not None:
            # Separate from the native SCF ledger: generated libraries own
            # their own bounded allocations and export/work observations.
            self.resource_diagnostics["generated_force"] = []
        items: list[BatchItemResult] = []
        for index, output in enumerate(output_array):
            builds = ctypes.c_uint64()
            count_status = self._library.generativeqc_batch_get_last_fock_builds(
                self._batch, index, ctypes.byref(builds)
            )
            if count_status not in (
                _native.STATUS_SUCCESS,
                _native.STATUS_NOT_IMPLEMENTED,
            ):
                _native.check(self._library, count_status)
            succeeded = output.status == _native.STATUS_SUCCESS
            detail = None if succeeded else self._item_failure_detail(index)
            dispersion = (
                None if correction_results is None else correction_results[index]
            )
            if succeeded and self._native_dispersion is not None:
                dispersion = self._native_dispersion.result(
                    index, native_compute_forces[index]
                )
            dispersion_failure_message = None
            if succeeded and dispersion is not None and not dispersion.ok:
                output.status = dispersion.status
                succeeded = False
                dispersion_failure_message = f"external correction failed ({dispersion.status}): {dispersion.message}"
            physical_residual_rms = None
            scf_getter = getattr(
                self._library, "generativeqc_batch_get_scf_diagnostic", None
            )
            if scf_getter is not None:
                diagnostic = _native.ScfDiagnostic(
                    ctypes.sizeof(_native.ScfDiagnostic), _native.ABI_VERSION
                )
                status = scf_getter(self._batch, index, ctypes.byref(diagnostic))
                if status != _native.STATUS_NOT_IMPLEMENTED:
                    _native.check(self._library, status, context=self._context)
                    physical_residual_rms = diagnostic.physical_residual_rms
            spin_squared = (
                _read_spin_squared(
                    self._library, self._batch, index=index, context=self._context
                )
                if succeeded and bool(output.converged)
                else None
            )
            forces = (
                copy_force_array(force_storage[index], self._atom_counts[index])
                if succeeded and native_compute_forces[index]
                else None
            )
            if (
                succeeded
                and dispersion is not None
                and compute_forces
                and not (
                    (
                        self._native_dispersion is not None
                        or self._intrinsic_dispersion_energy
                    )
                    and native_dft_forces[index]
                )
            ):
                if dispersion.gradient is None:
                    raise RuntimeError(
                        "successful external correction omitted requested dE/dR"
                    )
                if forces is None:
                    raise RuntimeError(
                        "external-correction force composition requires an electronic force"
                    )
                forces = forces - dispersion.gradient
            message = (
                dispersion_failure_message
                if dispersion_failure_message is not None
                else status_message(self._library, output.status)
            )
            total_energy = output.energy
            if (
                succeeded
                and dispersion is not None
                and not self._intrinsic_dispersion_energy
            ):
                total_energy += dispersion.energy
            correlation = None
            if self._calculator._method in (
                _native.METHOD_MP2,
                _native.METHOD_UMP2,
                _native.METHOD_RCCSD,
                _native.METHOD_RCCSD_T,
            ):
                correlation = _read_correlation_result(
                    self._library,
                    self._batch,
                    index=index,
                    context=self._context,
                )
            cc_performance = None
            if self._calculator._method in (
                _native.METHOD_RCCSD,
                _native.METHOD_RCCSD_T,
            ):
                cc_performance = _read_cc_performance_result(
                    self._library,
                    self._batch,
                    index=index,
                    context=self._context,
                )
            accuracy = None
            if succeeded and self._calculator._target_accuracy is not None:
                atoms = self._systems[index]
                if coordinates is not None and coordinates[index] is not None:
                    xyz = np.asarray(coordinates[index], dtype=np.float64).reshape(
                        -1, 3
                    )
                    atoms = tuple(
                        Atom(atom.atomic_number, tuple(position))
                        for atom, position in zip(atoms, xyz, strict=True)
                    )
                accuracy = self._calculator._accuracy_assessment(
                    atoms,
                    self._charges[index],
                    self._multiplicities[index],
                    bool(output.converged),
                )
            precision = self._calculator._precision_report(self._batch, index)
            if precision is not None:
                precision = dict(precision)
                if not succeeded or forces is None:
                    precision.pop("gradient", None)
            periodic_item_meta = None
            item_stress = (
                np.ctypeslib.as_array(stress_array[index].stress).copy().reshape(3, 3)
                if stress_array is not None and succeeded and bool(output.converged)
                else None
            )
            if self._periodic_cells is not None:
                from .periodic import (
                    KPointSampling,
                    OccupationMetadata,
                    PeriodicMetadata,
                    StressConvention,
                )

                cell_obj = self._periodic_cells[index]
                energy_components: dict[str, float] | None = None
                entropy_eh: float | None = None
                diag_fn = getattr(
                    self._library,
                    "generativeqc_batch_get_gfn2_periodic_energy_diagnostic_v1",
                    None,
                )
                if diag_fn is not None and succeeded and bool(output.converged):
                    pdiag = _native.Gfn2PeriodicEnergyDiagnosticV1(
                        ctypes.sizeof(_native.Gfn2PeriodicEnergyDiagnosticV1),
                        _native.ABI_VERSION,
                    )
                    pstatus = diag_fn(self._batch, index, ctypes.byref(pdiag))
                    if pstatus == _native.STATUS_SUCCESS and pdiag.available:
                        energy_components = {
                            "core": float(pdiag.core_energy),
                            "es2": float(pdiag.es2_energy),
                            "es3": float(pdiag.es3_energy),
                            "aes2": float(pdiag.aes2_energy),
                            "spin": float(pdiag.spin_energy),
                            "d4_two_body": float(pdiag.d4_two_body_energy),
                            "d4_atm": float(pdiag.d4_atm_energy),
                            "repulsion": float(pdiag.repulsion_energy),
                            "entropy": float(pdiag.entropy_energy),
                            "internal": float(pdiag.internal_energy),
                            "total": float(pdiag.total_energy),
                            "ewald_alpha_es2": float(pdiag.ewald_alpha_es2),
                            "ewald_alpha_aes2": float(pdiag.ewald_alpha_aes2),
                        }
                        entropy_eh = float(pdiag.entropy_energy)
                periodic_item_meta = PeriodicMetadata.from_cell(
                    cell_obj,
                    periodic_backend=backend_name(output.executed_backend),
                    kpoints=KPointSampling.gamma(),
                    occupations=OccupationMetadata(
                        scheme="fermi_dirac",
                        electronic_temperature_k=300.0,
                        objective="mermin_free_energy",
                        entropy_contribution_eh=entropy_eh,
                    ),
                    stress_convention=(
                        StressConvention() if item_stress is not None else None
                    ),
                    energy_components=energy_components,
                )
            items.append(
                BatchItemResult(
                    index=index,
                    status=output.status,
                    fock_builds=builds.value
                    if count_status == _native.STATUS_SUCCESS
                    else None,
                    status_message=message,
                    status_detail=detail,
                    scc_state=self._gfn2_scc_state_diagnostic(index),
                    energy=total_energy,
                    forces=forces,
                    converged=bool(output.converged),
                    iterations=output.iterations,
                    energy_change=output.energy_change,
                    density_rms=output.density_rms,
                    physical_residual_rms=physical_residual_rms,
                    spin_squared=spin_squared,
                    ks_diagnostic=read_ks_diagnostic(
                        self._library,
                        self._batch,
                        index,
                        expected_domain=self._calculator._ks_options.scf_domain,
                    )
                    if self._calculator._ks_options is not None
                    else None,
                    initial_guess=read_initial_guess_diagnostic(
                        self._library, self._batch, index
                    ),
                    correlation=correlation,
                    cc_performance=cc_performance,
                    dispersion=dispersion if succeeded else None,
                    executed_backend=backend_name(output.executed_backend),
                    bucket_id=output.bucket_id,
                    warm_start_used=bool(output.warm_start_used),
                    warm_start_fallback=bool(output.warm_start_fallback),
                    exchange_provider=(
                        self._calculator._ks_options.exchange_provider
                        if succeeded and self._calculator._ks_options is not None
                        else None
                    ),
                    basis_metadata=deepcopy(self._basis_metadata[index]),
                    precision=precision,
                    incremental_direct_jk=self._calculator._incremental_direct_jk_diagnostic(
                        self._batch, index
                    ),
                    accuracy=accuracy,
                    restart_origin=self._warm_state.origin(
                        index,
                        warm_start_used=bool(output.warm_start_used),
                        warm_start_fallback=bool(output.warm_start_fallback),
                    ),
                    stress=item_stress,
                    periodic=periodic_item_meta,
                )
            )
        result = BatchResult(tuple(items))
        self._last_statuses = tuple(item.status for item in result.items)
        for index, item in enumerate(result.items):
            if item.succeeded:
                self._warm_state.record_success(
                    index,
                    controls=deepcopy(controls),
                    backend="cuda" if item.executed_backend == "cuda" else "cpu",
                )
        if self._warm_state.projection_diagnostics:
            self._warm_state.projection_diagnostics["target_verification"] = "executed"
            self._warm_state.projection_diagnostics["target_results"] = [
                {
                    "index": i.index,
                    "converged": i.converged,
                    "status": i.status,
                    "energy": i.energy if i.succeeded else None,
                    "density_rms": i.density_rms if i.succeeded else None,
                    "iterations": i.iterations,
                    "fock_builds": i.fock_builds,
                    "restart_origin": i.restart_origin,
                }
                for i in result.items
            ]
        if (
            self._warm_state.checkpoint_diagnostics
            and "target_verification" in self._warm_state.checkpoint_diagnostics
        ):
            self._warm_state.checkpoint_diagnostics["target_verification"] = "executed"
            self._warm_state.checkpoint_diagnostics["target_results"] = [
                {
                    "index": i.index,
                    "converged": i.converged,
                    "status": i.status,
                    "energy": i.energy if i.succeeded else None,
                    "density_rms": i.density_rms if i.succeeded else None,
                    "restart_origin": i.restart_origin,
                }
                for i in result.items
            ]
        if strict:
            try:
                result.raise_for_failures()
            except RuntimeError as error:
                if self.resource_diagnostics is not None:
                    error.resource_diagnostics = self.resource_diagnostics
                raise
        if execution_plan is not None and all(item.succeeded for item in result.items):
            if execution_plan is not self.resource_plan:
                # The replay upgrade was admitted against the conservative
                # force inventory, not an unprepared native dense owner.
                self._allow_native_dense_force_replay = False
            self.resource_plan = execution_plan
            if self._calculator._capabilities.family == "density_functional":
                self._planned_properties = frozenset(current.identity.observables)
        return result

    def hessian_vector_products(
        self,
        index: int,
        directions: typing.Any,
        *,
        coordinates: Sequence[Sequence[float]] | np.ndarray | None = None,
        output_budget_bytes: int = 64 << 20,
        integral_budget_bytes: int = 64 << 20,
        grid_budget_bytes: int = 128 << 20,
        solver_options: typing.Any = None,
        max_eri_primitives: int | None = None,
        max_map_terms: int | None = None,
        numeric_budget_bytes: int | None = None,
        response_budget_bytes: int | None = None,
    ) -> typing.Any:
        """Apply linked CPU KS Hessian directions to one accepted batch item.

        Execute with KS export enabled before requesting an action. The index
        is in original input order. By default authenticate the preparation
        geometry; after replay at moved coordinates, supply that exact geometry
        in Bohr. A stale, failed, missing or unsupported state raises rather
        than running another SCF. Each panel is detached and published only on
        complete success. The derivative capacity is composed with any existing
        reserved fleet without changing its plan. Serialize with replay and
        close. See :ref:`python-batch-values`, :ref:`python-batch-errors`, and
        :ref:`python-batch-ownership`.
        """
        from ._native_cpu_hessian import run_prepared_panel

        self._ensure_open()
        if type(index) is not int or not 0 <= index < self.system_count:
            raise ValueError("prepared HVP requires a valid original system index")
        atoms = self._systems[index]
        if coordinates is not None:
            raw = np.asarray(coordinates)
            if raw.shape != (len(atoms), 3) or raw.dtype.kind not in "iuf":
                raise ValueError("coordinates must be finite with shape (natoms, 3)")
            with np.errstate(over="ignore", invalid="ignore"):
                xyz = np.asarray(raw, dtype=np.float64)
            if not np.isfinite(xyz).all():
                raise ValueError("coordinates must be finite with shape (natoms, 3)")
            atoms = tuple(
                Atom(atom.atomic_number, tuple(float(value) for value in position))
                for atom, position in zip(atoms, xyz, strict=True)
            )
        return run_prepared_panel(
            self,
            index,
            atoms,
            directions,
            integral_budget_bytes=integral_budget_bytes,
            grid_budget_bytes=grid_budget_bytes,
            output_budget_bytes=output_budget_bytes,
            solver_options=solver_options,
            max_eri_primitives=max_eri_primitives,
            max_map_terms=max_map_terms,
            numeric_budget_bytes=numeric_budget_bytes,
            response_budget_bytes=response_budget_bytes,
        )

    def save_checkpoint(
        self, path: typing.Any, *, max_bytes: typing.Any = 256 << 20
    ) -> typing.Any:
        """Atomically persist retained HF seeds, identities and source diagnostics.

        Failed/no-state items keep their input slots. A one-item prepared batch
        provides single-system checkpoint/restart with the same contract.
        """
        from .checkpoint import save_checkpoint

        return save_checkpoint(self, path, max_bytes=max_bytes)

    def load_checkpoint(
        self,
        path: typing.Any,
        *,
        allow_warm: typing.Any = False,
        strict: typing.Any = True,
        max_bytes: typing.Any = 256 << 20,
    ) -> typing.Any:
        """Restore compatible seeds as proposals for the next normal execution.

        Exact restart is the default. ``allow_warm`` permits changed geometry or
        numerical controls with the same scientific model. ``strict=False``
        preserves incompatible neighbors; corruption always rejects the file
        before any seed is applied. Runtime resources follow this target plan.
        """
        from .checkpoint import load_checkpoint

        return load_checkpoint(
            self, path, allow_warm=allow_warm, strict=strict, max_bytes=max_bytes
        )

    def clear_warm_starts(self) -> None:
        """Clear both native warm starts and the associated Python warm-state records."""
        self._ensure_open()
        _native.check(
            self._library,
            self._library.generativeqc_batch_clear_warm_starts(self._batch),
        )
        self._warm_state.clear()

    def initialize_from(
        self,
        source: typing.Any,
        *,
        policy: typing.Any = None,
        strict: typing.Any = True,
        maximum_host_bytes: typing.Any = 256 << 20,
    ) -> typing.Any:
        """Project a converged source batch into this fresh target's AO metric.

        The next execute rebuilds and converges the target equations. See
        ``generativeqc.progressive.initialize_from`` for compatibility and fallback.
        """
        from .progressive import initialize_from

        return initialize_from(
            self,
            source,
            policy=policy,
            strict=strict,
            maximum_host_bytes=maximum_host_bytes,
        )

    def set_warm_start_updates(self, enabled: bool) -> None:
        """Control whether successful executions replace retained densities.

        Disabling updates freezes the current per-system snapshots without
        disabling warm starts. It is intended for controlled A/B benchmarks
        where every replay must begin from exactly the same post-cold dm0.
        """

        self._ensure_open()
        _native.check(
            self._library,
            self._library.generativeqc_batch_set_warm_start_updates(
                self._batch, int(bool(enabled))
            ),
        )
        self._warm_state.updates = bool(enabled)

    def last_shell_class_profile(self) -> tuple[ShellClassProfileEntry, ...]:
        """Return work surviving the most recent final-density CUDA screening.

        Profiling is intentionally opt-in because collecting it adds a CUDA
        reduction and device-to-host copy outside the normal hot path.
        """

        self._ensure_open()
        if not self._shell_class_profiling:
            raise RuntimeError(
                "the batch was not prepared with shell_class_profiling=True"
            )
        return read_shell_class_profile(self._library, self._batch)

    def last_ppps_queue_profile(self) -> PppsQueueProfile:
        """Return production PPPS occupancy and primitive-divergence data.

        The batch must opt into ``shell_class_profiling``. Collection copies a
        compact signature for every screened PPPS ket task and is therefore a
        benchmark/debug operation, not part of normal endpoint timing.
        """

        self._ensure_open()
        if not self._shell_class_profiling:
            raise RuntimeError(
                "the batch was not prepared with shell_class_profiling=True"
            )
        return read_ppps_queue_profile(self._library, self._batch)

    def last_eigensolver_diagnostics(
        self,
    ) -> tuple[EigensolverDiagnostic, ...]:
        """Return one cached setup decision for every CUDA workload bucket."""

        self._ensure_open()
        return read_eigensolver_diagnostics(self._library, self._batch)

    def last_density_fitting_metric_diagnostics(
        self,
    ) -> tuple[DensityFittingMetricDiagnostic, ...]:
        """Return CUDA DF metric conditioning/allocation records from the last run."""

        self._ensure_open()
        return read_density_fitting_metric_diagnostics(self._library, self._batch)

    def last_inactive_eigensolver_profile(
        self,
    ) -> tuple[InactiveEigensolverProfileEntry, ...]:
        """Return device-timed iteration records from the last CUDA run."""

        self._ensure_open()
        if not self._inactive_eigensolver_profiling:
            raise RuntimeError(
                "the batch was not prepared with inactive_eigensolver_profiling=True"
            )
        return read_inactive_eigensolver_profile(self._library, self._batch)

    def close(self) -> None:
        """Release cached execution, correction, batch, context, and ledger resources."""
        self._native_dispersion = None
        if self._snapshot_grid_cache is not None:
            self._snapshot_grid_cache.clear()
            self._snapshot_grid_cache = None
        if self._dispersion_batch is not None:
            with suppress(Exception):
                self._dispersion_batch.close()
            self._dispersion_batch = None
        if self._stationary_cuda_execution is not None:
            with suppress(Exception):
                self._stationary_cuda_execution.close()
            self._stationary_cuda_execution = None
        if self._batch.value:
            if not self._progressive_native_handles_owned:
                self._library.generativeqc_batch_destroy(self._batch)
            self._batch = ctypes.c_void_p()
        if self._context.value:
            if self._owns_context and not self._progressive_native_handles_owned:
                self._library.generativeqc_context_destroy(self._context)
            self._context = ctypes.c_void_p()
        self._progressive_native_handles_owned = False
        if self._resource_ledger is not None:
            self._resource_ledger.close()

    def _progressive_native_handle_transfer(
        self, *, scheduler_library: typing.Any
    ) -> _ProgressiveNativeHandleTransfer | None:
        """Offer only isolated, ordinary one-item CPU RHF/UHF handles.

        The progressive native controller borrows these handles only during its
        synchronous callback schedule and destroys batch before context. Plans
        with resource leases, auxiliary providers, or Python-owned sidecars keep
        the existing Python close path. The scheduler and prepared owner must
        also resolve to the same native image and source identity because the
        scheduler's destroy functions consume both transferred handles.
        """
        self._ensure_open()
        if self._progressive_native_handles_owned:
            raise RuntimeError("progressive native handles were already transferred")
        if not self._owns_context:
            return None
        try:
            same_native_image = os.path.samefile(
                self._library._name, scheduler_library._name
            )
            same_source_identity = (
                self._library.generativeqc_get_source_identity()
                == scheduler_library.generativeqc_get_source_identity()
            )
        except (AttributeError, OSError, TypeError, ValueError):
            same_native_image = False
            same_source_identity = False
        calculator = self._calculator
        eligible = (
            same_native_image
            and same_source_identity
            and len(self._systems) == 1
            and calculator._device_name == "cpu"
            and calculator._method in (_native.METHOD_RHF, _native.METHOD_UHF)
            and calculator._density_fitting_mode == _native.DENSITY_FITTING_NONE
            and calculator._auxiliary_basis is None
            and calculator._initial_guess is None
            and calculator._resource_budget is None
            and calculator._dispersion_method_ir is None
            and self.resource_plan is None
            and self._resource_ledger is None
            and self._resource_prepare is None
            and self.resource_diagnostics is None
            and self._host_hessian_workspace_bytes is None
            and self._hessian_request is None
            and not self._shell_class_profiling
            and not self._inactive_eigensolver_profiling
            and self._ks_export
            and not self._output_aware_cpu_forces
            and not self._cpu_hybrid_energy_plan
            and self._dispersion_batch is None
            and self._native_dispersion is None
            and self._stationary_cuda_execution is None
            and self._snapshot_grid_cache is None
            and self._fixed_ks_resource_replay is None
            and not self._packed_force_plan
            and not self._dense_force_plan
            and not self._cpu_df_plan
            and not self._cpu_df_force_plan
            and not self._cpu_direct_host_plan
            and not self._cpu_direct_host_force_plan
            and not self._cuda_ks_host_plan
            and self._batch.value
            and self._context.value
        )
        if not eligible:
            return None
        return _ProgressiveNativeHandleTransfer(
            self._batch.value, self._context.value, self
        )

    def __enter__(self) -> Self:
        """Require an open batch and return it for context-managed use."""
        self._ensure_open()
        return self

    def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> None:
        """Release the prepared batch resources when leaving the context."""
        self.close()

    def __del__(self) -> None:
        """Attempt to close the batch, suppressing cleanup errors during finalization."""
        with suppress(Exception):
            self.close()
