"""Native precision fleets with bounded, sequential observable-audit ownership."""

from __future__ import annotations

from contextlib import ExitStack, suppress
from copy import deepcopy
from ctypes import sizeof
from dataclasses import dataclass, replace
from time import perf_counter
from typing import Any, Self

import numpy as np

from . import _native
from ._api_types import Atom
from ._named_ks import NativeKsDispersion
from ._observable_comparison import require_observable_comparison
from ._precision_candidate import require_candidate_classification
from ._precision_execution import (
    CandidateRetryPolicy,
    PrecisionEvent,
    PrecisionFleetEvent,
    PrecisionFleetItem,
    PrecisionFleetOutcome,
    PrecisionOutcome,
    PrecisionProtocolError,
    require_precision_fleet,
    run_precision_fleet,
)
from ._precision_seed_history import PairedSeedSnapshots
from ._precision_seed_lease import (
    UINT64_MAX,
    AuditSeedAction,
    AuditSeedCapture,
    AuditSeedRole,
    decide_precision_audit_seed_capture,
    precision_seed_lease_bytes_fit,
    require_precision_audit_seed_capture,
    require_precision_seed_lease_policy,
)
from ._warm_seed_native import require_seed_protocol, seed_capacity
from .batch import BatchResult, PreparedBatch
from .checkpoint import _resource_check
from .ks_diagnostics import KsTransportDiagnostic
from .precision_policy import (
    PrecisionBudgetError,
    PrecisionSolve,
    _model_identity,
    _solve_record,
)
from .profiles import canonical_hash


def _seed_identity(batch: Any) -> bytes:
    """Bind the actual prepared solver and ordered topology, not audit equivalence."""
    audit = getattr(batch, "_native_audit_seed_descriptor", None)
    solver_identity = (
        batch._calculator._model_signature()
        if audit is None
        else ("native-strict-audit-v1", batch._model_signature, audit)
    )
    return canonical_hash(
        [
            solver_identity,
            [
                [(atom.atomic_number, atom.position) for atom in atoms]
                for atoms in batch._systems
            ],
            batch.charges,
            batch.multiplicities,
        ]
    ).encode("ascii")


def _native_suspend_admitted(batch: Any) -> bool:
    """Allow transport-only native dispersion receipts, never live numeric sidecars.

    The receipt holds the Python batch, not a native pointer. Its queries use
    the newly published batch handle after replay, while the suspended shell
    is private. Compatibility correction owners still require Python cleanup.
    """
    if not (
        isinstance(batch, PreparedBatch)
        and batch._snapshot_grid_cache is None
        and batch._dispersion_batch is None
        and batch._stationary_cuda_execution is None
    ):
        return False
    receipt = batch._native_dispersion
    return receipt is None or (
        batch._calculator._device_name in ("cpu", "cuda")
        and type(receipt) is NativeKsDispersion
        and receipt.batch is batch
    )


@dataclass(frozen=True)
class _NativeAuditReference:
    owner: PreparedBatch
    tolerances: tuple[float, float, float]


@dataclass
class _PrecisionBatchItem:
    """Stateful operation adapters for one item under the native fleet owner."""

    operation: Any
    finish: Any


class _SeedHistory:
    """Account for Python metadata/host scratch, not native snapshots or identity."""

    def __init__(self, library: Any, count: int, maximum_bytes: int) -> None:
        self.snapshots = PairedSeedSnapshots(library, count, maximum_bytes)
        self.metadata: list[Any] = [None] * (count + 1)
        self.host_bytes = [0] * (count + 1)
        self.candidate_host_bound = 0
        self.replay_bytes = 0

    def _stage_capture(
        self, slot: int, batch: Any, candidate_plan: Any, *, replay_bytes: int = 0
    ) -> tuple:
        """Prepare all facade-owned copies before touching the native history."""
        warm_enabled = bool(batch._warm_state.enabled)
        bound, largest = seed_capacity(batch) if warm_enabled else (0, 0)
        # The checkpoint envelope includes validation scratch and a fixed
        # bookkeeping allowance. Also reserve per item for the Python metadata
        # and its transient deepcopy, independently of the numeric seed cap.
        metadata_bytes = 4096 * batch.system_count
        host_bound = (
            metadata_bytes
            + replay_bytes
            + _resource_check(
                batch,
                bound,
                largest,
                additional_host_bytes=metadata_bytes
                + replay_bytes
                + (sum(self.host_bytes) if slot == 0 else 0),
            )
        )
        if slot != 0 and candidate_plan is not None:
            limit = candidate_plan.budget.limits().get("host", UINT64_MAX)
            if not precision_seed_lease_bytes_fit(
                batch._library,
                candidate_plan.peak_bytes.get("host", 0) + self.candidate_host_bound,
                sum(self.host_bytes[1:]) + host_bound,
                limit,
            ):
                raise MemoryError(
                    "optional precision history exceeds candidate host headroom"
                )
        # An audit owner is already admitted with all retained histories in its
        # host reserve. Candidate capture accounts for them explicitly above.
        return (
            deepcopy(batch._warm_state) if warm_enabled else None,
            host_bound,
            _seed_identity(batch),
            bound,
        )

    def _publish_capture(self, slot: int, metadata: Any, host_bound: int) -> None:
        self.metadata[slot] = metadata
        self.host_bytes[slot] = host_bound
        if slot == 0:
            self.candidate_host_bound = host_bound

    def capture(self, slot: int, batch: Any, *, candidate_plan: Any = None) -> None:
        if not batch._warm_state.enabled:
            return
        metadata, host_bound, identity, bound = self._stage_capture(
            slot, batch, candidate_plan
        )
        self.snapshots.capture(slot, batch, identity, bound)
        self._publish_capture(slot, metadata, host_bound)

    def suspend(
        self, batch: PreparedBatch, replay_bytes: int = 0
    ) -> tuple[KsTransportDiagnostic | None, ...]:
        """Publish facade metadata only after the native candidate retires."""
        try:
            metadata, host_bound, identity, bound = self._stage_capture(
                0, batch, None, replay_bytes=replay_bytes
            )
        except MemoryError:
            if not replay_bytes or not batch._warm_state.enabled:
                raise
            # The existing nonoverlapping replay is still admitted without a
            # detached recipe when there is no headroom to retain one.
            replay_bytes = 0
            metadata, host_bound, identity, bound = self._stage_capture(0, batch, None)
        transport = self.snapshots.suspend(
            batch, identity, bound, replay_bytes=replay_bytes
        )
        self.replay_bytes = replay_bytes
        self._publish_capture(0, metadata, host_bound)
        diagnostics = []
        for record in transport:
            if record.abi_version == 0 and record.struct_size == 0:
                diagnostics.append(None)
                continue
            if (
                record.abi_version != _native.ABI_VERSION
                or record.struct_size != sizeof(record)
            ):
                raise RuntimeError("invalid native precision suspension transport")
            diagnostics.append(
                KsTransportDiagnostic(
                    **{
                        field: getattr(record, field)
                        for field, _ in record._fields_
                        if field not in ("struct_size", "abi_version")
                    }
                )
            )
        return tuple(diagnostics)

    def suspend_audit(
        self, slot: int, batch: PreparedBatch, *, candidate_plan: Any = None
    ) -> None:
        """Retire an audit batch only after native capture and facade staging succeed."""
        metadata, host_bound, identity, bound = self._stage_capture(
            slot, batch, candidate_plan
        )
        self.snapshots.suspend_audit(slot, batch, identity, bound)
        self._publish_capture(slot, metadata, host_bound)

    def restore(
        self, slot: int, batch: Any, *, updates: bool, identity: bytes | None = None
    ) -> None:
        """Stage facade state first; a failed native restore leaves history intact."""
        plan = batch.resource_plan
        if plan is not None:
            limit = plan.budget.limits().get("host")
            # Audits already carry the histories in their ResourceBudget
            # reserve. A rebuilt candidate instead needs an explicit check
            # against the *new* plan, not just the pre-rebuild prediction.
            additional = sum(self.host_bytes) if slot == 0 else 0
            if (
                limit is not None
                and plan.peak_bytes.get("host", 0) + additional > limit
            ):
                raise MemoryError(
                    "precision seed restore exceeds current host headroom"
                )
        metadata = deepcopy(self.metadata[slot])
        batch.set_warm_start_updates(updates)
        self.snapshots.restore(
            slot, batch, _seed_identity(batch) if identity is None else identity
        )
        batch._warm_state = metadata
        batch._warm_state.updates = updates

    def restore_candidate_and_consume(self, batch: Any, *, updates: bool) -> None:
        """Restore candidate slot 0 and retire it in one native operation."""
        plan = batch.resource_plan
        if plan is not None:
            limit = plan.budget.limits().get("host")
            if (
                limit is not None
                and plan.peak_bytes.get("host", 0) + sum(self.host_bytes) > limit
            ):
                raise MemoryError(
                    "precision seed restore exceeds current host headroom"
                )

        metadata = deepcopy(self.metadata[0])
        expected_present = metadata is not None
        if expected_present:
            if not batch._warm_state.enabled:
                raise RuntimeError("candidate seed history requires warm starts")
            metadata.updates = updates

        if self.replay_bytes:
            self.snapshots.resume(
                batch, _seed_identity(batch), present=expected_present, updates=updates
            )
            self.replay_bytes = 0
            if not expected_present:
                batch._warm_state.updates = updates
        else:
            batch.set_warm_start_updates(updates)
            if batch._warm_state.enabled:
                self.snapshots.restore_candidate_and_consume(
                    batch, _seed_identity(batch), expected_present=expected_present
                )

        if metadata is not None:
            batch._warm_state = metadata
        self.metadata[0] = None
        self.host_bytes[0] = 0
        self.candidate_host_bound = 0

    def drop(self, slot: int) -> None:
        self.snapshots.drop(slot)
        self.metadata[slot] = None
        self.host_bytes[slot] = self.replay_bytes if slot == 0 else 0
        if slot == 0:
            self.candidate_host_bound = self.replay_bytes

    def drop_audits(self) -> None:
        for slot in range(1, len(self.metadata)):
            if self.metadata[slot] is not None:
                self.drop(slot)


class PreparedPrecisionBatch:
    """Reuse one native candidate fleet and audit only items that need it.

    The prepared candidate supports the facade's full observable set, choosing
    strict SCF when AUTO lacks a force consumer. Singlepoint selection is not
    changed. Qualified calls retain native resources and frozen seeds exactly;
    audited calls release device residency and lazily rebuild on the next call.
    Warm proposals remain candidate-owned, even when an audited value replaces
    a candidate. Auditor densities never enter the candidate's warm history.
    """

    def __init__(
        self, facade: Any, systems: Any, *, maximum_seed_bytes: int, **options: Any
    ) -> None:
        """Prepare one candidate owner; do not preallocate any audit workspace."""
        if type(maximum_seed_bytes) is not int or not 0 <= maximum_seed_bytes < 2**63:
            raise ValueError(
                "maximum_seed_bytes must be a nonnegative int64 byte count"
            )
        self._facade = facade
        self._closed = False
        self._owner = None
        self._replay_owner = None
        self._history = None
        self._updates = True
        self._calculator, self._precision, self._reasons = facade._candidate_for(
            facade.capabilities.supported_properties
        )
        from .periodic import _normalize_finite_systems

        self._systems = _normalize_finite_systems(
            systems,
            method_name=getattr(
                self._calculator,
                "_method_name",
                getattr(facade.capabilities, "method", "<unknown>"),
            ),
            capabilities=facade.capabilities,
            operation="PreparedPrecisionBatch",
        )
        self._model_cache: list[tuple[tuple[Atom, ...], str] | None] = [
            None for _ in self._systems
        ]
        from .ecp import resolve_ecp

        if any(
            any(resolve_ecp(self._calculator._basis, atoms)[0])
            for atoms in self._systems
        ):
            raise NotImplementedError(
                "application precision ECP model identity is not implemented"
            )
        self._options = dict(options)
        require_precision_fleet(self._calculator._library)
        require_precision_seed_lease_policy(self._calculator._library)
        require_precision_audit_seed_capture(self._calculator._library)
        require_observable_comparison(self._calculator._library)
        require_candidate_classification(self._calculator._library)
        require_seed_protocol(self._calculator._library)
        self._signature = self._calculator._model_signature()
        self._history = _SeedHistory(
            self._calculator._library, self.system_count, maximum_seed_bytes
        )
        try:
            self._owner = self._calculator.prepare_batch(self._systems, **self._options)
            require_seed_protocol(self._owner._library)
            self._history.snapshots.require(self._owner._library)
            self._charges = self._owner.charges
            self._multiplicities = self._owner.multiplicities
            self._options.update(
                charges=self._charges, multiplicities=self._multiplicities
            )
            self._basis_metadata = self._owner.basis_metadata
            self.resource_plan = self._owner.resource_plan
            self.resource_diagnostics = self._owner.resource_diagnostics
            self._transport = tuple(None for _ in self._systems)
        except BaseException:
            self.close()
            raise

    @property
    def capabilities(self) -> Any:
        """Return this plan's actual property boundary without response promotion."""
        return replace(
            self._facade.capabilities,
            supported_properties=self._calculator.capabilities.supported_properties,
        )

    @property
    def system_count(self) -> int:
        """Return the fixed input slot count."""
        return len(self._systems)

    @property
    def atomic_numbers(self) -> tuple:
        """Return immutable, input-ordered nuclei."""
        return tuple(
            tuple(atom.atomic_number for atom in atoms) for atoms in self._systems
        )

    @property
    def charges(self) -> tuple:
        """Return snapshotted per-item charges."""
        return self._charges

    @property
    def multiplicities(self) -> tuple:
        """Return snapshotted per-item multiplicities."""
        return self._multiplicities

    @property
    def basis_metadata(self) -> Any:
        """Return detached native basis/model metadata."""
        return deepcopy(self._basis_metadata)

    @property
    def ks_transport_diagnostics(self) -> tuple:
        """Return the last candidate fleet's transport, including after suspension."""
        return self._transport

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("prepared precision batch is closed")
        if self._calculator._model_signature() != self._signature:
            raise ValueError("prepared precision model changed; prepare a new batch")

    def _resume(self) -> None:
        if self._owner is not None:
            return
        # Optional audit history must not crowd out candidate reconstruction.
        # Charge all detached arrays and worst-case validation scratch together
        # against the original plan, before allocating a new native owner.
        if self.resource_plan is not None:
            limit = self.resource_plan.budget.limits().get("host")
            if limit is None:
                limit = UINT64_MAX
            required = (
                self.resource_plan.peak_bytes.get("host", 0)
                + self._history.host_bytes[0]
            )
            if required > limit:
                raise MemoryError("candidate precision history exceeds host headroom")
            if not precision_seed_lease_bytes_fit(
                self._calculator._library,
                required,
                sum(self._history.host_bytes[1:]),
                limit,
            ):
                self._history.drop_audits()
        if self._replay_owner is not None:
            owner = self._replay_owner
            self._history.restore_candidate_and_consume(owner, updates=self._updates)
            self._owner = owner
            self._replay_owner = None
            return
        owner = self._calculator.prepare_batch(self._systems, **self._options)
        try:
            require_seed_protocol(owner._library)
            self._history.snapshots.require(owner._library)
            if owner._warm_state.enabled:
                self._history.restore_candidate_and_consume(
                    owner, updates=self._updates
                )
            else:
                owner.set_warm_start_updates(self._updates)
        except BaseException:
            owner.close()
            raise
        self._owner = owner

    def _suspend_candidate(self) -> None:
        """Retire a captured candidate before an independent auditor is prepared."""
        owner = self._owner
        native = _native_suspend_admitted(owner)
        replay_bytes = self._history.snapshots.replay_bytes(owner) if native else 0
        if native and not owner._warm_state.enabled and not replay_bytes:
            native = False
        try:
            if native:
                try:
                    self._transport = self._history.suspend(owner, replay_bytes)
                except MemoryError:
                    if owner._warm_state.enabled or not owner._batch.value:
                        raise
                    # A cold batch without recipe headroom still retires cleanly
                    # and falls back to non-recipe auditor preparation.
                    native = False
                    self._transport = owner.ks_transport_diagnostics
            else:
                self._history.capture(0, owner)
                self._transport = owner.ks_transport_diagnostics
        except BaseException:
            if native and not owner._batch.value:
                # A malformed receipt must not leave a retired owner reachable.
                self._owner = None
                with suppress(Exception):
                    owner.close()
                if replay_bytes:
                    # Never keep a recipe borrowing a now-destroyed context.
                    with suppress(Exception):
                        self.close()
            else:
                # Even a failed capture can materialize resident densities.
                with suppress(Exception):
                    self._transport = owner.ks_transport_diagnostics
            raise
        if native:
            self._owner = None
        if self._history.replay_bytes:
            # The Python shell retains only metadata, context and ledger. It
            # must not close those while the native recipe is replayable.
            self._replay_owner = owner
            return
        owner.close()
        self._owner = None

    def _candidate_model(self, index: int, atoms: tuple[Atom, ...]) -> str:
        """Reuse only geometry-bound provenance under the checked model signature.

        Keep at most one immutable geometry/identity pair per prepared slot,
        replacing it on movement rather than retaining a trajectory. Charge,
        multiplicity and topology are fixed by this plan; execute() rejects a
        changed calculator signature before lookup. No density, qualification,
        result or auditor identity is cached here.
        """
        cached = self._model_cache[index]
        if cached is not None and cached[0] == atoms:
            return cached[1]
        identity = _model_identity(
            self._calculator, atoms, self._charges[index], self._multiplicities[index]
        )
        self._model_cache[index] = (atoms, identity)
        return identity

    def _prepare_native_auditor(
        self,
        index: int,
        atoms: tuple[Atom, ...],
        requested: frozenset[str],
        *,
        tighter: bool,
    ) -> _NativeAuditReference | None:
        """Prepare an independent strict FP64 auditor from the frozen native recipe."""
        source = self._replay_owner
        if (
            source is None
            or not self._history.replay_bytes
            or not _native_suspend_admitted(source)
            or source._calculator._device_name not in ("cpu", "cuda")
            or source._calculator._precision_mode
            not in (_native.PRECISION_FP64, _native.PRECISION_AUTO)
            or (
                source.resource_plan is None
                and source._calculator._resource_budget is not None
            )
        ):
            return None
        retained_host = sum(self._history.host_bytes)
        if source.resource_plan is not None:
            allowed_requests = {"ks", "hf", "d3", "d4", "gcp", "vv10"}
            if any(
                request.name not in allowed_requests
                for request in source.resource_plan.requests
            ):
                return None
            primary_request = next(
                (
                    request
                    for request in source.resource_plan.requests
                    if request.name in ("ks", "hf")
                ),
                None,
            )
            if primary_request is None or (
                "forces" in requested
                and "forces" not in primary_request.identity.observables
            ):
                return None
            limits = source.resource_plan.budget.limits()
            host_limit = limits.get("host", UINT64_MAX)
            if (
                source.resource_plan.peak_bytes.get("host", 0) + retained_host
                > host_limit
            ):
                raise MemoryError(
                    "native precision auditor exceeds current host headroom"
                )
            device_limit = limits.get("device", UINT64_MAX)
            if source.resource_plan.peak_bytes.get("device", 0) > device_limit:
                raise MemoryError(
                    "native precision auditor exceeds current device headroom"
                )

        expected = self._facade._reference_tolerances(tighter=tighter)
        expected_controls = (
            expected["energy_tolerance"],
            expected["density_tolerance"],
            expected["screening_tolerance"],
        )
        role = AuditSeedRole.FALLBACK_VERIFICATION if tighter else AuditSeedRole.AUDIT
        candidate_identity = _seed_identity(source)
        coordinates = tuple(value for atom in atoms for value in atom.position)
        prepared = self._history.snapshots.prepare_auditor(
            source, candidate_identity, index, role, coordinates
        )
        if prepared is None:
            return None
        native_batch, controls = prepared
        native_controls = (
            controls.energy_tolerance,
            controls.density_tolerance,
            controls.screening_tolerance,
        )
        if controls.role != int(role) or native_controls != expected_controls:
            source._library.generativeqc_batch_destroy(native_batch)
            raise RuntimeError(
                "native precision auditor controls differ from the facade"
            )

        owner = None
        try:
            owner = PreparedBatch._from_native_precision_auditor(
                source,
                native_batch,
                index,
                atoms,
                audit_role=int(role),
                audit_tolerances=native_controls,
            )
            native_batch.value = None
            if (
                source._calculator._capabilities.family == "density_functional"
                and "forces" in requested
                and not owner._native_dft_force_eligible(0)
            ):
                owner.close()
                return None
            if source._native_dispersion is not None:
                receipt = source._native_dispersion
                if type(receipt) is not NativeKsDispersion:
                    owner.close()
                    raise RuntimeError(
                        "native precision auditor received an unsupported correction receipt"
                    )
                # The wrapper shallow-copies the candidate facade. Bind the
                # geometry-only receipt to this independently prepared batch,
                # not to the candidate handle consumed during suspension.
                owner._native_dispersion = NativeKsDispersion(owner, receipt.graph)
                # The native replay already includes dispersion/gCP in its
                # observables; the facade receipt only exposes diagnostics.
                owner._intrinsic_dispersion_energy = source._intrinsic_dispersion_energy
        except BaseException:
            if owner is not None:
                with suppress(Exception):
                    owner.close()
            elif native_batch.value:
                source._library.generativeqc_batch_destroy(native_batch)
            raise
        return _NativeAuditReference(owner, native_controls)

    def _validate_item(
        self,
        original: Any,
        coordinates: Any,
        requested: frozenset[str],
        started: float,
        reference_factory: Any,
        audit_calls: list,
    ) -> _PrecisionBatchItem:
        """Prepare operation adapters; native code owns all per-item transitions."""
        index = original.index
        atoms = self._systems[index]
        if coordinates is not None and coordinates[index] is not None:
            atoms = tuple(
                Atom(atom.atomic_number, tuple(position))
                for atom, position in zip(
                    atoms,
                    coordinates[index].reshape(-1, 3),
                    strict=True,
                )
            )
        model = self._candidate_model(index, atoms)
        backend = "cpu" if self._facade._options["device"] == "cpu" else "cuda"
        solves = []
        attempt = None
        audit_started = None
        candidate_failure_recorded = False

        if not original.succeeded:
            solves.append(
                PrecisionSolve(
                    "candidate",
                    self._precision,
                    None,
                    original.iterations,
                    None,
                    original.fock_builds,
                    original.executed_backend,
                    self._calculator._energy_tolerance,
                    self._calculator._density_tolerance,
                    self._calculator._screening_tolerance,
                    original.status_message,
                )
            )
            candidate_failure_recorded = True

        def reference(*, tighter: bool = False) -> Any:
            nonlocal attempt, audit_started
            attempt = {
                "index": index,
                "role": "fp64_fallback_verification" if tighter else "fp64_audit",
                "completed": False,
                "seconds": None,
            }
            audit_calls.append(attempt)
            audit_started = perf_counter()
            try:
                return reference_factory(
                    tighter=tighter,
                    index=index,
                    atoms=atoms,
                    requested=requested,
                )
            except BaseException as error:
                attempt["error"] = f"{type(error).__name__}: {error}"
                attempt["seconds"] = perf_counter() - audit_started
                raise

        def solve(calculator: Any, role: str, precision: str) -> Any:
            if role == "candidate":
                observed = original
                seconds = None
                if not observed.succeeded:
                    if not candidate_failure_recorded:
                        solves.append(
                            PrecisionSolve(
                                role,
                                precision,
                                None,
                                observed.iterations,
                                None,
                                observed.fock_builds,
                                observed.executed_backend,
                                calculator._energy_tolerance,
                                calculator._density_tolerance,
                                calculator._screening_tolerance,
                                observed.status_message,
                            )
                        )
                    raise RuntimeError(observed.status_message)
                record = _solve_record(
                    calculator,
                    observed,
                    role=role,
                    precision=precision,
                    seconds=seconds,
                    requested=requested,
                    atom_count=len(atoms),
                    backend=backend,
                )
            else:
                try:
                    native_reference = (
                        calculator
                        if isinstance(calculator, _NativeAuditReference)
                        else None
                    )
                    audit_calculator = (
                        native_reference.owner._calculator
                        if native_reference is not None
                        else calculator
                    )
                    with ExitStack() as cleanup:
                        if native_reference is None:
                            cleanup.callback(audit_calculator.clear_cache)
                        else:
                            cleanup.callback(native_reference.owner.close)
                        if native_reference is None and (
                            _model_identity(
                                audit_calculator,
                                atoms,
                                self._charges[index],
                                self._multiplicities[index],
                            )
                            != model
                        ):
                            raise ValueError(
                                "precision audit cannot change the scientific model"
                            )
                        require_seed_protocol(audit_calculator._library)
                        require_precision_audit_seed_capture(audit_calculator._library)
                        if native_reference is None:
                            owner = audit_calculator.prepare_batch(
                                [atoms],
                                charges=[self._charges[index]],
                                multiplicities=[self._multiplicities[index]],
                                warm_start=self._options.get("warm_start", True),
                            )
                            cleanup.enter_context(owner)
                        else:
                            owner = native_reference.owner
                        require_seed_protocol(owner._library)
                        self._history.snapshots.require(owner._library)
                        slot = index + 1
                        audit_role = (
                            AuditSeedRole.AUDIT
                            if role == "fp64_audit"
                            else AuditSeedRole.FALLBACK_VERIFICATION
                        )
                        identity = _seed_identity(owner)
                        seed_action = self._history.snapshots.audit_action(
                            slot, audit_role, identity
                        )
                        if seed_action == AuditSeedAction.RESTORE:
                            self._history.restore(
                                slot,
                                owner,
                                updates=self._updates,
                                identity=identity,
                            )
                        else:
                            owner.set_warm_start_updates(self._updates)
                        observed = owner.execute(
                            strict=False, properties=requested
                        ).items[0]
                        attempt.update(
                            status=observed.status,
                            fock_builds=observed.fock_builds,
                            iterations=observed.iterations,
                            warm_start_used=observed.warm_start_used,
                        )
                        if not observed.succeeded:
                            raise RuntimeError(observed.status_message)
                        observed = replace(observed, index=index)
                        record = _solve_record(
                            audit_calculator,
                            observed,
                            role=role,
                            precision=precision,
                            seconds=None,
                            requested=requested,
                            atom_count=len(atoms),
                            backend=backend,
                            native_tolerances=(
                                None
                                if native_reference is None
                                else native_reference.tolerances
                            ),
                        )
                        capture_action = decide_precision_audit_seed_capture(
                            audit_calculator._library,
                            audit_role,
                            audit_succeeded=observed.succeeded,
                            warm_start_updates=self._updates,
                        )
                        if (
                            capture_action == AuditSeedCapture.RETAIN
                            and owner._warm_state.enabled
                        ):
                            # A stale identity runs cold, but the old slot stays
                            # valid until replacement is committed.
                            try:
                                if _native_suspend_admitted(owner):
                                    self._history.suspend_audit(
                                        slot,
                                        owner,
                                        candidate_plan=self.resource_plan,
                                    )
                                else:
                                    self._history.capture(
                                        slot,
                                        owner,
                                        candidate_plan=self.resource_plan,
                                    )
                            except (MemoryError, NotImplementedError):
                                pass
                    attempt["completed"] = True
                except BaseException as error:
                    attempt["error"] = f"{type(error).__name__}: {error}"
                    raise
                finally:
                    attempt["seconds"] = perf_counter() - audit_started
                record = replace(record, seconds=attempt["seconds"])
            solves.append(record)
            return observed

        operation, finish = self._facade._precision_endpoint_operations(
            candidate_calculator=self._calculator,
            candidate_precision=self._precision,
            requested=requested,
            route_reasons=list(self._reasons),
            model=model,
            solves=solves,
            solve=solve,
            started=started,
            reference_factory=reference,
        )

        def finalize(outcome: PrecisionFleetOutcome) -> Any:
            precision_outcome = PrecisionOutcome(int(outcome))
            result = finish(precision_outcome)
            return replace(
                result,
                precision_validation=replace(
                    result.precision_validation,
                    schema_version=2,
                    endpoint_seconds=None,
                    timing_scope="shared_batch_endpoint",
                ),
                fock_builds=sum(stage.fock_builds for stage in solves)
                if all(stage.fock_builds is not None for stage in solves)
                else None,
            )

        return _PrecisionBatchItem(operation, finalize)

    def execute(
        self, coordinates: Any = None, *, strict: bool = False, properties: Any = None
    ) -> BatchResult:
        """Execute one fleet, preserving per-item failures and complete audit cost.

        Coordinate semantics and units match PreparedBatch. Per-item validation
        uses schema2 timing: shared candidate seconds are None, while the batch
        report owns the measured fleet/end-to-end duration. Failed audits publish
        no numerical result. strict=True raises only after all peers are handled.
        """
        with self._facade._lock:
            self._ensure_open()
            require_precision_fleet(self._calculator._library)
            require_precision_seed_lease_policy(self._calculator._library)
            require_precision_audit_seed_capture(self._calculator._library)
            require_observable_comparison(self._calculator._library)
            require_candidate_classification(self._calculator._library)
            require_seed_protocol(self._calculator._library)
            self._history.snapshots.require(self._calculator._library)
            if self._options.get("warm_start", True):
                self._history.snapshots.require_audit_suspend(self._calculator._library)
            if self._owner is not None:
                require_seed_protocol(self._owner._library)
            started = perf_counter()
            requested = self._facade._properties(properties)
            if requested - self.capabilities.supported_properties:
                raise ValueError(
                    "properties are unavailable for this prepared precision plan"
                )
            if coordinates is not None:
                if len(coordinates) != self.system_count:
                    raise ValueError(
                        "coordinate list must match the prepared batch size"
                    )
                # Preserve shape/dtype for native malformed-input semantics while
                # preventing caller mutations between candidate and audit solves.
                coordinates = tuple(
                    None if value is None else np.array(value, copy=True)
                    for value in coordinates
                )
                for value in coordinates:
                    if value is not None:
                        value.setflags(write=False)
            resume_seconds = 0.0
            candidate = None
            candidate_seconds = 0.0
            budget = None
            suspension_seconds = 0.0
            suspension_error = None
            audit_calls = []

            def reference_factory(
                *,
                tighter: bool = False,
                index: int | None = None,
                atoms: Any = None,
                requested: frozenset[str] | None = None,
            ) -> Any:
                if self._owner is not None or suspension_error is not None:
                    raise PrecisionProtocolError(
                        "native precision fleet requested an independent owner before suspension"
                    )
                if index is not None and atoms is not None and requested is not None:
                    native = self._prepare_native_auditor(
                        index, atoms, requested, tighter=tighter
                    )
                    if native is not None:
                        return native
                return self._facade._reference(
                    tighter=tighter,
                    _host_reservation=(
                        budget,
                        sum(self._history.host_bytes),
                    ),
                )

            active: tuple[int, _PrecisionBatchItem] | None = None
            items = []
            item_failure_types = (
                RuntimeError,
                ValueError,
                TypeError,
                ArithmeticError,
                MemoryError,
                OSError,
            )

            def operate(
                index: int | None,
                event: PrecisionEvent | PrecisionFleetEvent,
                candidate_statuses: Any,
            ) -> int:
                nonlocal active, candidate, candidate_seconds, budget
                nonlocal resume_seconds, suspension_seconds, suspension_error
                if event == PrecisionFleetEvent.CANDIDATE_BATCH:
                    if index is not None:
                        raise PrecisionProtocolError(
                            "native precision fleet gave the candidate batch an item index"
                        )
                    self._resume()
                    if (
                        _native_suspend_admitted(self._owner)
                        and self._owner._warm_state.enabled
                    ):
                        self._history.snapshots.require_suspend(self._owner._library)
                    resume_seconds = perf_counter() - started
                    candidate_started = perf_counter()
                    candidate = self._owner.execute(
                        coordinates, strict=False, properties=requested
                    )
                    candidate_seconds = perf_counter() - candidate_started
                    self.resource_plan = self._owner.resource_plan
                    self.resource_diagnostics = deepcopy(
                        self._owner.resource_diagnostics
                    )
                    self._transport = self._owner.ks_transport_diagnostics
                    budget = (
                        self.resource_plan.budget
                        if self.resource_plan is not None
                        else self._calculator._resource_budget
                    )
                    if candidate_statuses is None:
                        raise PrecisionProtocolError(
                            "native precision fleet omitted candidate status storage"
                        )
                    if len(candidate.items) != self.system_count:
                        raise PrecisionProtocolError(
                            "native candidate fleet returned the wrong item count"
                        )
                    for item_index, candidate_item in enumerate(candidate.items):
                        candidate_statuses[item_index] = int(candidate_item.status)
                    return 0
                if index is None or not 0 <= index < self.system_count:
                    raise PrecisionProtocolError(
                        "native precision fleet omitted the current item index"
                    )
                if candidate is None:
                    raise PrecisionProtocolError(
                        "native precision fleet omitted the candidate batch operation"
                    )
                if event in (
                    PrecisionFleetEvent.SUSPEND_CANDIDATE,
                    PrecisionFleetEvent.SUSPENSION_FAILURE,
                ):
                    began = perf_counter()
                    try:
                        if event == PrecisionFleetEvent.SUSPENSION_FAILURE:
                            if suspension_error is None:
                                raise PrecisionProtocolError(
                                    "native precision fleet reported no suspension error"
                                )
                            raise suspension_error
                        if self._owner is None:
                            raise PrecisionProtocolError(
                                "native precision fleet repeated candidate suspension"
                            )
                        # A failed export must not expose stale movement totals.
                        self._transport = (None,) * self.system_count
                        self._suspend_candidate()
                    except BaseException as error:
                        suspension_error = error
                        audit_calls.append(
                            {
                                "index": index,
                                "role": "fp64_audit",
                                "completed": False,
                                "seconds": perf_counter() - began,
                                "error": f"{type(error).__name__}: {error}",
                            }
                        )
                        raise
                    finally:
                        if event == PrecisionFleetEvent.SUSPEND_CANDIDATE:
                            suspension_seconds += perf_counter() - began
                    return 0
                if active is None:
                    session = self._validate_item(
                        candidate.items[index],
                        coordinates,
                        requested,
                        started,
                        reference_factory,
                        audit_calls,
                    )
                    active = (index, session)
                elif index != active[0]:
                    raise PrecisionProtocolError(
                        "native precision fleet switched items before publication"
                    )
                decision = active[1].operation(event)
                if event == PrecisionEvent.CLASSIFY:
                    return 1 - decision
                return decision

            def publish_failure(original: Any, error: BaseException) -> None:
                """Record failure diagnostics without retaining solver tracebacks."""
                validation = (
                    error.validation
                    if isinstance(error, PrecisionBudgetError)
                    else None
                )
                if validation is not None:
                    validation = replace(
                        validation,
                        schema_version=2,
                        endpoint_seconds=None,
                        timing_scope="shared_batch_endpoint",
                    )
                items.append(
                    replace(
                        original,
                        status=_native.STATUS_OUT_OF_MEMORY
                        if isinstance(error, MemoryError)
                        else _native.STATUS_NUMERICAL_FAILURE,
                        status_message=(
                            f"application precision failed "
                            f"({type(error).__name__}): {error}"
                        ),
                        energy=float("nan"),
                        forces=None,
                        converged=False,
                        precision=None,
                        precision_validation=validation,
                        fock_builds=None,
                    )
                )

            def publish(index: int, fleet_item: PrecisionFleetItem) -> None:
                """Detach the selected result and end this item's solver lifetime."""
                nonlocal active
                original = candidate.items[index]
                if fleet_item.outcome == PrecisionFleetOutcome.PRESERVED_FAILURE:
                    items.append(original)
                    return
                session, active = active, None
                if fleet_item.outcome == PrecisionFleetOutcome.ITEM_FAILED:
                    if fleet_item.error is None:
                        raise PrecisionProtocolError(
                            "native precision fleet failed an item without an exception"
                        )
                    publish_failure(original, fleet_item.error)
                    return
                if session is None or session[0] != index:
                    raise PrecisionProtocolError(
                        "native precision fleet selected an item without operations"
                    )
                try:
                    items.append(session[1].finish(fleet_item.outcome))
                except PrecisionProtocolError:
                    raise
                except item_failure_types as error:
                    publish_failure(original, error)

            run_precision_fleet(
                self._calculator._library,
                self.system_count,
                CandidateRetryPolicy.BUDGET_FOCK
                if self._facade._budget_fock
                else CandidateRetryPolicy.DISABLED,
                operate,
                item_failure_types=item_failure_types,
                publish_item=publish,
            )
            if candidate is None:
                raise PrecisionProtocolError(
                    "native precision fleet omitted the candidate batch operation"
                )
            seeds = self._history.snapshots.query(0)
            result = BatchResult(
                tuple(items),
                precision_validation={
                    "schema_version": 1,
                    "profile": self._facade.policy.profile,
                    "candidate_calls": 1,
                    "candidate_seconds": candidate_seconds,
                    "candidate_fock_builds": [
                        item.fock_builds for item in candidate.items
                    ],
                    "candidate_precision": [item.precision for item in candidate.items],
                    "resume_seconds": resume_seconds,
                    "suspension_seconds": suspension_seconds,
                    "audit_calls": audit_calls,
                    "endpoint_seconds": perf_counter() - started,
                    "seed_bytes_retained": seeds.numeric_bytes,
                    "audit_seed_bytes_retained": seeds.total_numeric_bytes
                    - seeds.numeric_bytes,
                    "scope": "complete-fleet-and-sequential-independent-audits",
                },
            )
            if strict:
                result.raise_for_failures()
            return result

    def set_warm_start_updates(self, enabled: bool) -> None:
        """Freeze or update both independent histories without exchanging seeds."""
        with self._facade._lock:
            self._ensure_open()
            if self._owner is not None:
                self._owner.set_warm_start_updates(enabled)
            self._updates = bool(enabled)

    def clear_warm_starts(self) -> None:
        """Discard candidate and independent audit seeds without closing the plan."""
        with self._facade._lock:
            self._ensure_open()
            if self._owner is not None:
                self._owner.clear_warm_starts()
            if self._replay_owner is not None:
                self._replay_owner._warm_state.clear()
            self._history.drop(0)
            self._history.drop_audits()

    def close(self) -> None:
        """Drain and release native residency and detached seed ownership."""
        with self._facade._lock:
            try:
                if self._owner is not None:
                    self._owner.close()
            finally:
                self._owner = None
                if self._history is not None:
                    self._history.snapshots.close()
                    self._history = None
                if self._replay_owner is not None:
                    self._replay_owner.close()
                    self._replay_owner = None
                self._closed = True
                self._model_cache.clear()

    def __enter__(self) -> Self:
        """Require an open owner for context-managed execution."""
        self._ensure_open()
        return self

    def __exit__(self, *_: object) -> None:
        """Close the plan even after an execution exception."""
        self.close()

    def __del__(self) -> None:
        """Best-effort cleanup for abandoned or partially constructed owners."""
        with suppress(Exception):
            self.close()
