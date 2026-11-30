"""Native precision fleets with bounded, sequential observable-audit ownership."""

from __future__ import annotations

from contextlib import ExitStack, suppress
from copy import deepcopy
from dataclasses import replace
from time import perf_counter
from typing import Any, Self

import numpy as np

from . import _native
from ._api_types import Atom
from ._observable_comparison import require_observable_comparison
from ._precision_candidate import require_candidate_classification
from ._precision_execution import (
    CandidateAction,
    CandidateRetryPolicy,
    decide_candidate_action,
    require_candidate_action,
    require_precision_schedule,
)
from ._precision_seed_lease import (
    UINT64_MAX,
    AuditSeedAction,
    AuditSeedCapture,
    AuditSeedRole,
    decide_precision_audit_seed_action,
    decide_precision_audit_seed_capture,
    precision_seed_lease_bytes_fit,
    require_precision_audit_seed_action,
    require_precision_audit_seed_capture,
    require_precision_seed_lease_policy,
)
from ._warm_seed_native import require_seed_protocol
from .batch import BatchResult
from .checkpoint import _resource_check
from .precision_policy import (
    PrecisionBudgetError,
    PrecisionSolve,
    _model_identity,
    _solve_record,
)


def _seed_capacity(batch: Any) -> tuple[int, int]:
    """Ask the prepared owner for bounds before any seed materialization."""
    from ._warm_seed_native import seed_capacity

    return seed_capacity(batch)


class _SeedLease:
    """Detach only the supplying solver's seeds before releasing its device owner.

    Native snapshots own numeric storage independently of the source context.
    This is same-model transport, never candidate-to-auditor transport.
    Native restoration validates source overlap/occupations and target SCF still
    executes. Numeric staging and its validation scratch remain bounded.
    """

    def __init__(self, batch: Any, maximum_bytes: int) -> None:
        self.signature = batch._calculator._model_signature()
        self.systems = batch._systems
        self.metadata = deepcopy(batch._warm_state)
        self._snapshot = None
        self.numeric_bytes = 0
        self.largest_density_bytes = 0
        self.reserved_host_bytes = 0
        if not batch._warm_state.enabled:
            return
        bound, largest_bound = _seed_capacity(batch)
        if not precision_seed_lease_bytes_fit(batch._library, bound, 0, maximum_bytes):
            raise MemoryError("precision audit seed staging exceeds maximum_seed_bytes")
        _resource_check(batch, bound, largest_bound)
        from ._warm_seed_native import capture_snapshot

        snapshot = capture_snapshot(batch, bound)
        try:
            self.numeric_bytes = snapshot.numeric_bytes
            self.largest_density_bytes = snapshot.largest_density_bytes
            self.reserved_host_bytes = _resource_check(
                batch, self.numeric_bytes, self.largest_density_bytes
            )
        except BaseException:
            snapshot.close()
            raise
        self._snapshot = snapshot

    @property
    def storage(self) -> list[np.ndarray]:
        """Expose detached diagnostic arrays without shifting production ownership."""
        return self._snapshot.diagnostic_arrays() if self._snapshot is not None else []

    def restore(self, batch: Any, *, updates: bool) -> None:
        """Rebind the same model, retaining frozen source geometry and metadata."""
        if (
            batch._calculator._model_signature() != self.signature
            or batch._systems != self.systems
        ):
            raise ValueError("precision seed lease model/topology changed")
        if self._snapshot is not None:
            _resource_check(batch, self.numeric_bytes, self.largest_density_bytes)
            self._snapshot.restore(batch)
        batch._warm_state = deepcopy(self.metadata)
        batch.set_warm_start_updates(updates)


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
        self._seeds = None
        self._maximum_seed_bytes = maximum_seed_bytes
        self._updates = True
        self._calculator, self._precision, self._reasons = facade._candidate_for(
            facade.capabilities.supported_properties
        )
        self._systems = tuple(
            tuple(Atom.from_value(atom) for atom in system) for system in systems
        )
        self._model_cache: list[tuple[tuple[Atom, ...], str] | None] = [
            None for _ in self._systems
        ]
        # One independent audit seed per slot, never a result cache. Tighter
        # fallback verification remains cold and cannot overwrite this history.
        self._audit_seeds: list[_SeedLease | None] = [None for _ in self._systems]
        from .ecp import resolve_ecp

        if any(
            any(resolve_ecp(self._calculator._basis, atoms)[0])
            for atoms in self._systems
        ):
            raise NotImplementedError(
                "application precision ECP model identity is not implemented"
            )
        self._options = dict(options)
        require_precision_schedule(self._calculator._library)
        require_candidate_action(self._calculator._library)
        require_precision_seed_lease_policy(self._calculator._library)
        require_precision_audit_seed_action(self._calculator._library)
        require_precision_audit_seed_capture(self._calculator._library)
        require_observable_comparison(self._calculator._library)
        require_candidate_classification(self._calculator._library)
        require_seed_protocol(self._calculator._library)
        self._signature = self._calculator._model_signature()
        self._owner = self._calculator.prepare_batch(self._systems, **self._options)
        try:
            require_seed_protocol(self._owner._library)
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
            if not precision_seed_lease_bytes_fit(
                self._calculator._library,
                self.resource_plan.peak_bytes.get("host", 0)
                + (self._seeds.reserved_host_bytes if self._seeds is not None else 0),
                sum(seed.reserved_host_bytes for seed in self._audit_seeds if seed),
                limit,
            ):
                self._audit_seeds = [None] * self.system_count
        owner = self._calculator.prepare_batch(self._systems, **self._options)
        try:
            require_seed_protocol(owner._library)
            if self._seeds is not None:
                self._seeds.restore(owner, updates=self._updates)
            else:
                owner.set_warm_start_updates(self._updates)
        except BaseException:
            owner.close()
            raise
        self._owner = owner
        self._seeds = None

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

    def _validate_item(
        self,
        original: Any,
        coordinates: Any,
        requested: frozenset[str],
        started: float,
        reference_factory: Any,
        audit_calls: list,
    ) -> Any:
        """Isolate item audits, recording setup failures as well as solved work."""
        index = original.index
        solves = []
        attempt = None
        audit_started = None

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
                return reference_factory(tighter=tighter)
            except BaseException as error:
                attempt["error"] = f"{type(error).__name__}: {error}"
                attempt["seconds"] = perf_counter() - audit_started
                raise

        def solve(calculator: Any, role: str, precision: str) -> Any:
            if role == "candidate":
                observed = original
                seconds = None
                if not observed.succeeded:
                    # A failed approximate final-state check is still real
                    # work. Keep its native count (or unknown), then let the
                    # shared controller perform its one strict retry. Shared
                    # fleet time cannot be assigned to an individual member.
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
                    with ExitStack() as cleanup:
                        cleanup.callback(calculator.clear_cache)
                        if (
                            _model_identity(
                                calculator,
                                atoms,
                                self._charges[index],
                                self._multiplicities[index],
                            )
                            != model
                        ):
                            raise ValueError(
                                "precision audit cannot change the scientific model"
                            )
                        require_seed_protocol(calculator._library)
                        require_precision_audit_seed_capture(calculator._library)
                        with calculator.prepare_batch(
                            [atoms],
                            charges=[self._charges[index]],
                            multiplicities=[self._multiplicities[index]],
                            warm_start=self._options.get("warm_start", True),
                        ) as owner:
                            require_seed_protocol(owner._library)
                            lease = self._audit_seeds[index]
                            audit_role = (
                                AuditSeedRole.AUDIT
                                if role == "fp64_audit"
                                else AuditSeedRole.FALLBACK_VERIFICATION
                            )
                            identity_matches = lease is not None and (
                                lease.signature == calculator._model_signature()
                                and lease.systems == (atoms,)
                            )
                            seed_action = decide_precision_audit_seed_action(
                                calculator._library,
                                audit_role,
                                seed_present=lease is not None,
                                identity_matches=identity_matches,
                            )
                            if seed_action == AuditSeedAction.DROP_STALE:
                                self._audit_seeds[index] = lease = None
                            if seed_action == AuditSeedAction.RESTORE:
                                if lease is None:
                                    raise RuntimeError(
                                        "native audit-seed action requested a missing lease"
                                    )
                                lease.restore(owner, updates=self._updates)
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
                                calculator,
                                observed,
                                role=role,
                                precision=precision,
                                seconds=None,
                                requested=requested,
                                atom_count=len(atoms),
                                backend=backend,
                            )
                            capture_action = decide_precision_audit_seed_capture(
                                calculator._library,
                                audit_role,
                                audit_succeeded=observed.succeeded,
                                warm_start_updates=self._updates,
                            )
                            if capture_action == AuditSeedCapture.RETAIN:
                                # Drop the old copy before staging a replacement.
                                # Retention is optional: a small seed/host budget
                                # keeps the complete cold audit instead of failing
                                # an otherwise valid observable calculation.
                                self._audit_seeds[index] = lease = None
                                occupied = self._seeds.numeric_bytes + sum(
                                    seed.numeric_bytes
                                    for seed in self._audit_seeds
                                    if seed
                                )
                                try:
                                    self._audit_seeds[index] = _SeedLease(
                                        owner, self._maximum_seed_bytes - occupied
                                    )
                                except (MemoryError, NotImplementedError):
                                    pass
                    attempt["completed"] = True
                except BaseException as error:
                    self._audit_seeds[index] = None
                    attempt["error"] = f"{type(error).__name__}: {error}"
                    raise
                finally:
                    attempt["seconds"] = perf_counter() - audit_started
                record = replace(record, seconds=attempt["seconds"])
            solves.append(record)
            return observed

        try:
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
            backend = (
                "cpu_reference" if self._facade._options["device"] == "cpu" else "cuda"
            )
            result = self._facade._validate_endpoint(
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
        except (
            RuntimeError,
            ValueError,
            TypeError,
            ArithmeticError,
            MemoryError,
            OSError,
        ) as error:
            validation = (
                error.validation if isinstance(error, PrecisionBudgetError) else None
            )
            if validation is not None:
                validation = replace(
                    validation,
                    schema_version=2,
                    endpoint_seconds=None,
                    timing_scope="shared_batch_endpoint",
                )
            return replace(
                original,
                status=_native.STATUS_OUT_OF_MEMORY
                if isinstance(error, MemoryError)
                else _native.STATUS_NUMERICAL_FAILURE,
                status_message=f"application precision failed ({type(error).__name__}): {error}",
                energy=float("nan"),
                forces=None,
                converged=False,
                precision=None,
                precision_validation=validation,
                fock_builds=None,
            )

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
            require_precision_schedule(self._calculator._library)
            require_candidate_action(self._calculator._library)
            require_precision_seed_lease_policy(self._calculator._library)
            require_precision_audit_seed_action(self._calculator._library)
            require_precision_audit_seed_capture(self._calculator._library)
            require_observable_comparison(self._calculator._library)
            require_candidate_classification(self._calculator._library)
            require_seed_protocol(self._calculator._library)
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
            self._resume()
            resume_seconds = perf_counter() - started
            candidate_started = perf_counter()
            candidate = self._owner.execute(
                coordinates, strict=False, properties=requested
            )
            candidate_seconds = perf_counter() - candidate_started
            self.resource_plan = self._owner.resource_plan
            self.resource_diagnostics = deepcopy(self._owner.resource_diagnostics)
            self._transport = self._owner.ks_transport_diagnostics
            budget = (
                self.resource_plan.budget
                if self.resource_plan is not None
                else self._calculator._resource_budget
            )
            suspension_seconds = 0.0
            suspension_error = None
            audit_calls = []

            def reference_factory(*, tighter: bool = False) -> Any:
                nonlocal suspension_seconds, suspension_error
                if suspension_error is not None:
                    raise suspension_error
                if self._owner is not None:
                    began = perf_counter()
                    try:
                        # A failed refresh must not expose a stale pre-export
                        # snapshot as the candidate's final movement total.
                        self._transport = (None,) * self.system_count
                        try:
                            bound, _ = _seed_capacity(self._owner)
                            if not precision_seed_lease_bytes_fit(
                                self._owner._library,
                                bound,
                                sum(
                                    seed.numeric_bytes
                                    for seed in self._audit_seeds
                                    if seed
                                ),
                                self._maximum_seed_bytes,
                            ):
                                self._audit_seeds = [None] * self.system_count
                            seeds = _SeedLease(self._owner, self._maximum_seed_bytes)
                        except BaseException:
                            # Even a partial export can materialize resident
                            # densities. Preserve that movement without hiding
                            # the original staging failure if its query fails.
                            with suppress(Exception):
                                self._transport = self._owner.ks_transport_diagnostics
                            raise
                        # Exporting warm states may itself perform D2H work.
                        # Capture it before destroying the only native owner.
                        self._transport = self._owner.ks_transport_diagnostics
                        self._owner.close()
                        self._owner = None
                        self._seeds = seeds
                    except BaseException as error:
                        suspension_error = error
                        raise
                    finally:
                        suspension_seconds += perf_counter() - began
                return self._facade._reference(
                    tighter=tighter,
                    _host_reservation=(
                        budget,
                        self._seeds.reserved_host_bytes
                        + sum(
                            seed.reserved_host_bytes
                            for seed in self._audit_seeds
                            if seed
                        ),
                    ),
                )

            items = []
            for original in candidate.items:
                action = decide_candidate_action(
                    self._calculator._library,
                    original.status,
                    CandidateRetryPolicy.BUDGET_FOCK
                    if self._facade._budget_fock
                    else CandidateRetryPolicy.DISABLED,
                )
                if action == CandidateAction.PRESERVE_FAILURE:
                    items.append(original)
                    continue
                items.append(
                    self._validate_item(
                        original,
                        coordinates,
                        requested,
                        started,
                        reference_factory,
                        audit_calls,
                    )
                )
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
                    "seed_bytes_retained": 0
                    if self._seeds is None
                    else self._seeds.numeric_bytes,
                    "audit_seed_bytes_retained": sum(
                        seed.numeric_bytes for seed in self._audit_seeds if seed
                    ),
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
            self._seeds = None
            self._audit_seeds = [None] * self.system_count

    def close(self) -> None:
        """Drain and release native residency and detached seed ownership."""
        with self._facade._lock:
            if self._owner is not None:
                self._owner.close()
                self._owner = None
            self._seeds = None
            self._audit_seeds.clear()
            self._model_cache.clear()
            self._closed = True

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
