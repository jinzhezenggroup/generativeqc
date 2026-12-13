"""Synchronous transport for the native bounded progressive-HF schedule.

Only an already selected target library is consulted. Operations retain their
own scientific owners; callback exceptions are caught before the C boundary,
then re-raised with their original traceback after native-directed cleanup.
"""

from __future__ import annotations

import ctypes
import os
import sys
import typing
from copy import deepcopy
from dataclasses import asdict, dataclass
from enum import IntEnum
from hashlib import sha256

import numpy as np

from . import _fleet_projection_native, _hf_physical_native, _native, _projection_native
from ._result_translation import backend_name, status_message
from .initial_guess import decode_initial_guess_diagnostic
from .profiles import canonical_hash
from .projection import ProjectionPolicy, _immutable


class HFEvent(IntEnum):
    """Version-one operations; callback results are operation-specific flags."""

    PREPARE_SOURCE = 0
    EXECUTE_SOURCE = 1
    PREPARE_TARGET = 2
    PROJECT = 3
    EXECUTE_TARGET = 4
    RETAIN_TARGET = 5
    CLOSE_TARGET = 6
    CLOSE_SOURCE = 7
    AUDIT_TARGET = 8


@dataclass(frozen=True)
class HFOperationResult:
    """Callback flags and an optional explicit prepared-handle transfer."""

    flags: int = 0
    native_owner: typing.Any = None


class _HFOperationOutputV2(ctypes.Structure):
    """Version-two callback output; non-null handles transfer ownership."""

    _fields_ = [
        ("flags", ctypes.c_uint32),
        ("batch", ctypes.c_void_p),
        ("context", ctypes.c_void_p),
    ]


def run_hf_schedule(library: typing.Any, operation: typing.Callable) -> str:
    """Run the required native stage and prepared-owner lifetime controller.

    ``operation(event, exception_info)`` returns flags and must close its owner
    when asked, including when an earlier operation failed. Cleanup receives the
    first exception's type, value and traceback, as a context manager would.
    """
    pending = None

    def invoke(event: HFEvent) -> int | HFOperationResult:
        nonlocal pending
        try:
            return operation(event, pending or (None, None, None))
        except BaseException:
            if pending is None:
                pending = sys.exc_info()
            raise

    query_v2 = getattr(library, "generativeqc_progressive_hf_run_v2", None)
    query_v1 = getattr(library, "generativeqc_progressive_hf_run_v1", None)
    if query_v2 is None and query_v1 is None:
        raise RuntimeError(
            "selected native library lacks the progressive HF execution protocol; "
            "install a matching native library"
        )
    transfer_count = 0
    if query_v2 is not None:
        callback_type_v2 = ctypes.CFUNCTYPE(
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.POINTER(_HFOperationOutputV2),
        )

        @callback_type_v2
        def callback(_state: int | None, event: int, output: typing.Any) -> int:
            nonlocal transfer_count
            try:
                response = invoke(HFEvent(event))
                if isinstance(response, HFOperationResult):
                    flags = response.flags
                    transfer = response.native_owner
                else:
                    flags = response
                    transfer = None
                output.contents.flags = flags
                if transfer is not None:
                    if event not in (HFEvent.PREPARE_SOURCE, HFEvent.PREPARE_TARGET):
                        raise ValueError(
                            "prepared handles may transfer only during prepare"
                        )
                    output.contents.batch = transfer.batch
                    output.contents.context = transfer.context
                    transfer.commit()
                    transfer_count += 1
                return 0
            except BaseException:  # noqa: BLE001 - Never unwind through libffi.
                return 1

        query_v2.argtypes = [
            callback_type_v2,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_size_t,
        ]
        query_v2.restype = ctypes.c_int
        query = query_v2
        callback_handle = callback
    else:
        callback_type_v1 = ctypes.CFUNCTYPE(
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
        )

        @callback_type_v1
        def callback(_state: int | None, event: int, output: typing.Any) -> int:
            try:
                response = invoke(HFEvent(event))
                output[0] = (
                    response.flags
                    if isinstance(response, HFOperationResult)
                    else response
                )
                return 0
            except BaseException:  # noqa: BLE001 - Never unwind through libffi.
                return 1

        query_v1.argtypes = [
            callback_type_v1,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_size_t,
        ]
        query_v1.restype = ctypes.c_int
        query = query_v1
        callback_handle = callback
    receipt = (ctypes.c_uint64 * 2)()
    status = query(callback_handle, None, receipt, len(receipt))
    if pending is not None:
        raise pending[1].with_traceback(pending[2])
    _native.check(library, status)
    mandatory = sum(
        1 << event
        for event in (
            HFEvent.PREPARE_SOURCE,
            HFEvent.EXECUTE_SOURCE,
            HFEvent.PREPARE_TARGET,
            HFEvent.EXECUTE_TARGET,
            HFEvent.CLOSE_TARGET,
            HFEvent.CLOSE_SOURCE,
        )
    )
    completed, flags = receipt
    if (
        completed & mandatory != mandatory
        or completed >> len(HFEvent)
        or flags & ~15
        or bool(completed & (1 << HFEvent.PROJECT)) != bool(flags & 1)
        or (bool(flags & 4) and not flags & 2)
        or bool(completed & (1 << HFEvent.RETAIN_TARGET)) != bool(flags & 4)
        or (bool(flags & 8) and not flags & 4)
        or bool(completed & (1 << HFEvent.AUDIT_TARGET)) != bool(flags & 8)
    ):
        raise RuntimeError(
            "native progressive HF controller returned an inconsistent receipt"
        )
    if query_v2 is None:
        return "native-v1"
    return "native-v2-paired" if transfer_count == 2 else f"native-v2-{transfer_count}"


_FLAG_COMPUTE_TARGET_FORCES = 1 << 0
_FLAG_RUN_PHYSICAL_AUDIT = 1 << 1

_PROJECTION_NOT_ATTEMPTED = 0
_PROJECTION_ACCEPTED = 1
_PROJECTION_REJECTED = 2
_PROJECTION_SKIPPED_FAILED_SOURCE = 3

_AUDIT_UNAVAILABLE = 0
_AUDIT_SUCCEEDED = 1
_AUDIT_BUDGET_EXHAUSTED = 2
_AUDIT_FAILED = 3


class _ProgressiveStageResultV1(ctypes.Structure):
    """Detached per-stage HF execution receipt published by execute_v1."""

    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("status", ctypes.c_int32),
        ("executed_backend", ctypes.c_int32),
        ("bucket_id", ctypes.c_uint32),
        ("converged", ctypes.c_uint32),
        ("iterations", ctypes.c_uint32),
        ("warm_start_used", ctypes.c_uint32),
        ("warm_start_fallback", ctypes.c_uint32),
        ("fock_builds_available", ctypes.c_uint32),
        ("precision_available", ctypes.c_uint32),
        ("initial_guess_available", ctypes.c_uint32),
        ("incremental_direct_jk_available", ctypes.c_uint32),
        ("physical_residual_available", ctypes.c_uint32),
        ("energy", ctypes.c_double),
        ("energy_change", ctypes.c_double),
        ("density_rms", ctypes.c_double),
        ("physical_residual_rms", ctypes.c_double),
        ("fock_builds", ctypes.c_uint64),
        ("precision", _native.PrecisionProvenance),
        ("initial_guess", _native.InitialGuessDiagnosticDescriptor),
        ("incremental_direct_jk", _native.IncrementalDirectJkDiagnostic),
        ("status_detail", ctypes.c_char * 512),
    ]


class _ProgressiveRequestV1(ctypes.Structure):
    """Borrowed descriptors and caller buffers for native progressive HF."""

    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
        ("source_context", ctypes.POINTER(_native.ContextDescriptor)),
        ("source_system", ctypes.c_void_p),
        ("source_auxiliary", ctypes.c_void_p),
        ("source_method", ctypes.POINTER(_native.MethodDescriptor)),
        ("target_context", ctypes.POINTER(_native.ContextDescriptor)),
        ("target_system", ctypes.c_void_p),
        ("target_auxiliary", ctypes.c_void_p),
        ("target_method", ctypes.POINTER(_native.MethodDescriptor)),
        ("target_coordinates", ctypes.POINTER(ctypes.c_double)),
        ("target_coordinate_count", ctypes.c_uint64),
        ("projection_controls", ctypes.POINTER(_fleet_projection_native.Controls)),
        ("audit_controls", ctypes.POINTER(_hf_physical_native._Controls)),
        ("audit_min_provider_host_bytes", ctypes.c_uint64),
        ("audit_device_budget_bytes", ctypes.c_uint64),
        ("target_forces", ctypes.POINTER(ctypes.c_double)),
        ("target_force_capacity", ctypes.c_uint64),
        ("target_density", ctypes.POINTER(ctypes.c_double)),
        ("target_density_capacity", ctypes.c_uint64),
        ("audit_overlap", ctypes.POINTER(ctypes.c_double)),
        ("audit_overlap_capacity", ctypes.c_uint64),
    ]


class _ProgressiveResultV1(ctypes.Structure):
    """Detached end-to-end progressive HF execution, projection and audit receipt."""

    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("projection_status", ctypes.c_uint32),
        ("audit_status", ctypes.c_uint32),
        ("target_density_retained", ctypes.c_uint32),
        ("target_spin_count", ctypes.c_uint32),
        ("target_ao_count", ctypes.c_uint64),
        ("receipt", ctypes.c_uint64 * 2),
        ("source_setup_seconds", ctypes.c_double),
        ("source_execution_seconds", ctypes.c_double),
        ("target_setup_seconds", ctypes.c_double),
        ("projection_seconds", ctypes.c_double),
        ("target_execution_seconds", ctypes.c_double),
        ("target_cleanup_seconds", ctypes.c_double),
        ("source_cleanup_seconds", ctypes.c_double),
        ("verification_seconds", ctypes.c_double),
        ("source", _ProgressiveStageResultV1),
        ("target", _ProgressiveStageResultV1),
        ("projection_item", _fleet_projection_native.Item),
        ("audit_energy", ctypes.c_double),
        ("audit_energy_difference", ctypes.c_double),
        ("audit_maximum_commutator", ctypes.c_double),
        ("audit_rms_commutator", ctypes.c_double),
        ("audit_fock_builds", ctypes.c_uint64),
        ("audit_auxiliary_rank", ctypes.c_uint64),
        ("audit_error", ctypes.c_char * 512),
        ("error_detail", ctypes.c_char * 512),
    ]


@dataclass(frozen=True)
class NativeProgressiveExecution:
    """Detached outputs from one synchronous native progressive HF execution."""

    execution_owner: str
    source: typing.Any
    target: typing.Any
    projection: dict
    target_density: np.ndarray | None
    physical_audit: typing.Any
    physical_audit_error: str | None
    physical_audit_budget_exhausted: bool
    source_setup_seconds: float
    source_execution_seconds: float
    target_setup_seconds: float
    projection_seconds: float
    target_execution_seconds: float
    target_cleanup_seconds: float
    source_cleanup_seconds: float
    verification_seconds: float


def has_any_protocol(library: typing.Any) -> bool:
    """Report whether the selected library exports any progressive HF controller."""
    return any(
        getattr(library, name, None) is not None
        for name in (
            "generativeqc_progressive_hf_execute_v1",
            "generativeqc_progressive_hf_run_v2",
            "generativeqc_progressive_hf_run_v1",
        )
    )


def _bind_execute_v1(library: typing.Any) -> typing.Any | None:
    func = getattr(library, "generativeqc_progressive_hf_execute_v1", None)
    if func is None:
        return None
    func.argtypes = [
        ctypes.POINTER(_ProgressiveRequestV1),
        ctypes.POINTER(_ProgressiveResultV1),
    ]
    func.restype = ctypes.c_int32
    return func


def _same_native_library(first: typing.Any, second: typing.Any) -> bool:
    if first is second:
        return True
    try:
        return os.path.samefile(first._name, second._name) and (
            first.generativeqc_get_source_identity()
            == second.generativeqc_get_source_identity()
        )
    except (AttributeError, OSError, TypeError, ValueError):
        return False


def can_execute_natively(
    source_calculator: typing.Any,
    target_calculator: typing.Any,
    projection_policy: typing.Any,
) -> bool:
    """Recognize built-in Calculator pairs eligible for single-call native execution.

    Custom/duck-typed calculators, external ResourceBudget leases, custom
    ProjectionPolicy subclasses, and older v1/v2-only libraries keep the
    explicit callback/compatibility path.
    """
    from .calculator import Calculator

    if type(source_calculator) is not Calculator or (
        type(target_calculator) is not Calculator
    ):
        return False
    if source_calculator._method not in (_native.METHOD_RHF, _native.METHOD_UHF):
        return False
    if source_calculator._method != target_calculator._method:
        return False
    if source_calculator._device_name not in ("cpu", "cuda") or (
        target_calculator._device_name not in ("cpu", "cuda")
    ):
        return False
    if (
        source_calculator._resource_budget is not None
        or target_calculator._resource_budget is not None
    ):
        return False
    if not _same_native_library(source_calculator._library, target_calculator._library):
        return False
    if projection_policy is not None and not _projection_native._supported_policy(
        projection_policy
    ):
        return False
    return _bind_execute_v1(target_calculator._library) is not None


def _decode_precision(provenance: _native.PrecisionProvenance) -> dict:
    return {
        "policy_version": provenance.policy_version,
        "requested_mode": (
            "auto" if provenance.requested_mode == _native.PRECISION_AUTO else "fp64"
        ),
        "effective_bits": provenance.effective_bits,
        "mixed_precision_fock_threshold": provenance.mixed_precision_fock_threshold,
        "strict_refinement_applied": bool(provenance.strict_refinement_applied),
        "mixed_precision_reserved_error": provenance.mixed_precision_reserved_error,
        "refinement_iterations": provenance.refinement_iterations,
        "mixed_stage_fock_builds": provenance.mixed_stage_fock_builds,
        "strict_stage_fock_builds": provenance.strict_stage_fock_builds,
        "post_scf_fock_builds": provenance.post_scf_fock_builds,
        "execution_retries": provenance.execution_retries,
        "mixed_admission_census": provenance.mixed_admission_census,
        "final_residual_audits": provenance.final_residual_audits,
        "skipped_final_fock_builds": provenance.skipped_final_fock_builds,
        "operator_work_counters_valid": bool(provenance.operator_work_counters_valid),
    }


def _decode_incremental_direct_jk(
    value: _native.IncrementalDirectJkDiagnostic,
) -> dict:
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


def _stage_to_batch_item(
    library: typing.Any,
    calculator: typing.Any,
    stage: _ProgressiveStageResultV1,
    *,
    atoms: tuple,
    charge: int,
    multiplicity: int,
    basis_metadata: dict,
    forces: np.ndarray | None,
    projection_accepted: bool,
) -> typing.Any:
    from .batch import BatchItemResult

    succeeded = stage.status == _native.STATUS_SUCCESS
    warm_used = bool(stage.warm_start_used)
    warm_fallback = bool(stage.warm_start_fallback)
    if warm_fallback:
        restart_origin = "cold_fallback"
    elif warm_used and projection_accepted:
        restart_origin = "basis_projection"
    elif warm_used:
        restart_origin = "in_process_warm"
    else:
        restart_origin = "cold"
    detail = stage.status_detail.decode() if stage.status_detail else None
    accuracy = None
    if succeeded and calculator._target_accuracy is not None:
        accuracy = calculator._accuracy_assessment(
            atoms, charge, multiplicity, bool(stage.converged)
        )
    precision = (
        _decode_precision(stage.precision) if stage.precision_available else None
    )
    initial_guess = (
        decode_initial_guess_diagnostic(stage.initial_guess)
        if stage.initial_guess_available
        else None
    )
    incremental_jk = (
        _decode_incremental_direct_jk(stage.incremental_direct_jk)
        if stage.incremental_direct_jk_available
        else None
    )
    return BatchItemResult(
        index=0,
        status=stage.status,
        fock_builds=stage.fock_builds if stage.fock_builds_available else None,
        status_message=status_message(library, stage.status),
        status_detail=detail,
        energy=stage.energy,
        forces=forces if succeeded else None,
        converged=bool(stage.converged),
        iterations=stage.iterations,
        energy_change=stage.energy_change,
        density_rms=stage.density_rms,
        physical_residual_rms=(
            stage.physical_residual_rms if stage.physical_residual_available else None
        ),
        ks_diagnostic=None,
        initial_guess=initial_guess,
        correlation=None,
        cc_performance=None,
        dispersion=None,
        executed_backend=backend_name(stage.executed_backend),
        bucket_id=stage.bucket_id,
        warm_start_used=warm_used,
        warm_start_fallback=warm_fallback,
        exchange_provider=None,
        basis_metadata=deepcopy(basis_metadata),
        precision=precision,
        incremental_direct_jk=incremental_jk,
        accuracy=accuracy,
        restart_origin=restart_origin,
    )


def _ao_count(calculator: typing.Any, atoms: tuple) -> int:
    return sum(
        2 * s.angular_momentum + 1
        if calculator._basis_representation == _native.BASIS_SPHERICAL
        else (s.angular_momentum + 1) * (s.angular_momentum + 2) // 2
        for s in calculator._shells_for_atoms(atoms)
    )


def _validate_receipt(completed: int, flags: int, *, run_audit: bool) -> None:
    mandatory = sum(
        1 << event
        for event in (
            HFEvent.PREPARE_SOURCE,
            HFEvent.EXECUTE_SOURCE,
            HFEvent.PREPARE_TARGET,
            HFEvent.EXECUTE_TARGET,
            HFEvent.CLOSE_TARGET,
            HFEvent.CLOSE_SOURCE,
        )
    )
    expected_audit = bool(run_audit and (flags & 8))
    if (
        completed & mandatory != mandatory
        or completed >> len(HFEvent)
        or flags & ~15
        or bool(completed & (1 << HFEvent.PROJECT)) != bool(flags & 1)
        or (bool(flags & 4) and not flags & 2)
        or bool(completed & (1 << HFEvent.RETAIN_TARGET)) != bool(flags & 4)
        or (bool(flags & 8) and not flags & 4)
        or bool(completed & (1 << HFEvent.AUDIT_TARGET)) != expected_audit
    ):
        raise RuntimeError(
            "native progressive HF controller returned an inconsistent receipt"
        )


def execute_progressive_hf(
    source_calculator: typing.Any,
    target_calculator: typing.Any,
    atoms: tuple,
    *,
    charge: int,
    multiplicity: int,
    compute_forces: bool,
    run_audit: bool,
    maximum_host_bytes: int,
    maximum_verification_host_bytes: int | None = None,
    projection_policy: ProjectionPolicy | None = None,
    problem: typing.Any = None,
    include_failed_source_projection_item: bool = False,
) -> NativeProgressiveExecution:
    """Run the complete two-stage progressive HF pipeline in one native call.

    Source/target preparation, source SCF, basis projection, target SCF,
    density retention, reverse-order owner cleanup, and (when requested) the
    independent fixed-density target physical audit all execute synchronously
    in C++ with zero Python stage callbacks.
    """
    library = target_calculator._library
    execute = _bind_execute_v1(library)
    if execute is None:
        raise RuntimeError(
            "selected native library lacks generativeqc_progressive_hf_execute_v1"
        )
    if type(maximum_host_bytes) is not int or not 0 < maximum_host_bytes < 2**64:
        raise ValueError("maximum_host_bytes must be a positive 64-bit integer")
    if run_audit and (
        type(maximum_verification_host_bytes) is not int
        or not 0 < maximum_verification_host_bytes < 2**64
    ):
        raise ValueError("maximum verification host bytes must be positive")
    policy = (
        ProjectionPolicy(maximum_ao=sys.maxsize)
        if projection_policy is None
        else projection_policy
    )

    source_metadata = source_calculator.basis_metadata(
        atoms, charge=charge, multiplicity=multiplicity
    )
    target_metadata = target_calculator.basis_metadata(
        atoms, charge=charge, multiplicity=multiplicity
    )
    unrestricted = target_calculator._method == _native.METHOD_UHF
    spins = 2 if unrestricted else 1
    n_target = _ao_count(target_calculator, atoms)
    natoms = len(atoms)

    # Preserve preliminary-guess / CUDA host reservations in the native audit
    # admission gate without weakening any existing budget boundary.
    audit_min_provider_bytes = 0
    if run_audit and (
        target_calculator._initial_guess is not None
        or target_calculator._device_name == "cuda"
    ):
        try:
            plan_est = target_calculator.estimate_resources(
                [atoms], charges=[charge], multiplicities=[multiplicity]
            )
            audit_min_provider_bytes = int(plan_est.peak_bytes["host"])
        except NotImplementedError:
            audit_min_provider_bytes = 0

    source_ctx_desc = source_calculator._context_descriptor()
    target_ctx_desc = target_calculator._context_descriptor()
    coords = np.ascontiguousarray([atom.position for atom in atoms], dtype=np.float64)
    coords_flat = coords.reshape(-1)
    forces_buf = (
        np.empty((natoms, 3), dtype=np.float64)
        if compute_forces
        else np.empty(0, dtype=np.float64)
    )
    density_buf = np.empty((spins, n_target, n_target), dtype=np.float64)
    overlap_buf = (
        np.empty((n_target, n_target), dtype=np.float64)
        if run_audit
        else np.empty(0, dtype=np.float64)
    )

    projection_controls = _fleet_projection_native.Controls(
        ctypes.sizeof(_fleet_projection_native.Controls),
        _native.ABI_VERSION,
        0,
        0,
        min(policy.maximum_ao, (1 << 64) - 1),
        maximum_host_bytes,
        policy.relative_threshold,
        policy.validation_tolerance,
        policy.maximum_residual,
    )
    fitted_target = (
        target_calculator._density_fitting_mode != _native.DENSITY_FITTING_NONE
    )
    audit_controls = _hf_physical_native._Controls(
        ctypes.sizeof(_hf_physical_native._Controls),
        _native.ABI_VERSION,
        int(unrestricted),
        int(fitted_target),
        target_calculator._diis_history,
        0,
        maximum_verification_host_bytes if run_audit else 1,
        target_calculator._screening_tolerance,
        target_calculator._density_fitting_relative_threshold,
    )

    meta_ctx = ctypes.c_void_p()
    source_sys = ctypes.c_void_p()
    source_aux = ctypes.c_void_p()
    target_sys = ctypes.c_void_p()
    target_aux = ctypes.c_void_p()
    _native.check(
        library,
        library.generativeqc_context_create(
            ctypes.byref(target_ctx_desc), ctypes.byref(meta_ctx)
        ),
    )
    try:
        source_sys = source_calculator._create_native_system(
            meta_ctx, atoms, charge, multiplicity
        )
        if source_calculator._auxiliary_basis is not None:
            source_aux = source_calculator._create_native_system(
                meta_ctx,
                atoms,
                charge,
                multiplicity,
                source_calculator._auxiliary_basis,
            )
        target_sys = target_calculator._create_native_system(
            meta_ctx, atoms, charge, multiplicity
        )
        if target_calculator._auxiliary_basis is not None:
            target_aux = target_calculator._create_native_system(
                meta_ctx,
                atoms,
                charge,
                multiplicity,
                target_calculator._auxiliary_basis,
            )
        source_method_desc = source_calculator._method_descriptor(
            source_aux if source_aux.value else None, systems=(atoms,)
        )
        target_method_desc = target_calculator._method_descriptor(
            target_aux if target_aux.value else None, systems=(atoms,)
        )
        flags = (_FLAG_COMPUTE_TARGET_FORCES if compute_forces else 0) | (
            _FLAG_RUN_PHYSICAL_AUDIT if run_audit else 0
        )
        request = _ProgressiveRequestV1(
            struct_size=ctypes.sizeof(_ProgressiveRequestV1),
            abi_version=_native.ABI_VERSION,
            flags=flags,
            reserved=0,
            source_context=ctypes.pointer(source_ctx_desc),
            source_system=source_sys,
            source_auxiliary=source_aux if source_aux.value else None,
            source_method=ctypes.pointer(source_method_desc),
            target_context=ctypes.pointer(target_ctx_desc),
            target_system=target_sys,
            target_auxiliary=target_aux if target_aux.value else None,
            target_method=ctypes.pointer(target_method_desc),
            target_coordinates=coords_flat.ctypes.data_as(
                ctypes.POINTER(ctypes.c_double)
            ),
            target_coordinate_count=coords_flat.size,
            projection_controls=ctypes.pointer(projection_controls),
            audit_controls=ctypes.pointer(audit_controls) if run_audit else None,
            audit_min_provider_host_bytes=audit_min_provider_bytes,
            audit_device_budget_bytes=(
                target_calculator._density_fitting_memory_budget_bytes or 0
            ),
            target_forces=(
                forces_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
                if compute_forces
                else None
            ),
            target_force_capacity=forces_buf.size if compute_forces else 0,
            target_density=density_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            target_density_capacity=density_buf.size,
            audit_overlap=(
                overlap_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
                if run_audit
                else None
            ),
            audit_overlap_capacity=overlap_buf.size if run_audit else 0,
        )
        result = _ProgressiveResultV1(
            struct_size=ctypes.sizeof(_ProgressiveResultV1),
            abi_version=_native.ABI_VERSION,
        )
        status = execute(ctypes.byref(request), ctypes.byref(result))
        if status != _native.STATUS_SUCCESS:
            detail = result.error_detail.decode() if result.error_detail else ""
            message = detail or status_message(library, status)
            error_cls = {
                _native.STATUS_INVALID_ARGUMENT: ValueError,
                _native.STATUS_NOT_IMPLEMENTED: NotImplementedError,
                _native.STATUS_OUT_OF_MEMORY: MemoryError,
            }.get(status, RuntimeError)
            raise error_cls(message)
    finally:
        for handle in (target_aux, target_sys, source_aux, source_sys):
            if handle.value:
                library.generativeqc_system_destroy(handle)
        if meta_ctx.value:
            library.generativeqc_context_destroy(meta_ctx)

    _validate_receipt(result.receipt[0], result.receipt[1], run_audit=run_audit)
    projection_accepted = result.projection_status == _PROJECTION_ACCEPTED
    source_item = _stage_to_batch_item(
        library,
        source_calculator,
        result.source,
        atoms=atoms,
        charge=charge,
        multiplicity=multiplicity,
        basis_metadata=source_metadata,
        forces=None,
        projection_accepted=False,
    )
    target_forces = forces_buf.copy() if compute_forces else None
    target_item = _stage_to_batch_item(
        library,
        target_calculator,
        result.target,
        atoms=atoms,
        charge=charge,
        multiplicity=multiplicity,
        basis_metadata=target_metadata,
        forces=target_forces,
        projection_accepted=projection_accepted,
    )
    target_density = (
        _immutable(density_buf.copy()) if result.target_density_retained else None
    )

    row = result.projection_item
    if result.projection_status == _PROJECTION_SKIPPED_FAILED_SOURCE:
        if include_failed_source_projection_item:
            item_report = {
                "index": 0,
                "accepted": False,
                "reason": "source item has no successful current SCF result",
                "source_model_identity": source_metadata["model_identity"],
                "target_model_identity": target_metadata["model_identity"],
                "spins": [],
            }
            projection: dict = {
                "schema": "generativeqc.basis_projection",
                "version": 1,
                "policy": asdict(policy),
                "items": [item_report],
                "seconds": result.projection_seconds,
                "placement": "native progressive HF controller",
                "execution_owner": "native_progressive_hf",
                "status": "skipped_failed_source",
                "reason": source_item.status_message,
                "target_verification": "executed",
                "target_results": [
                    {
                        "index": 0,
                        "converged": target_item.converged,
                        "status": target_item.status,
                        "energy": target_item.energy if target_item.succeeded else None,
                        "density_rms": (
                            target_item.density_rms if target_item.succeeded else None
                        ),
                        "iterations": target_item.iterations,
                        "fock_builds": target_item.fock_builds,
                        "restart_origin": target_item.restart_origin,
                    }
                ],
            }
        else:
            projection = {
                "schema": "generativeqc.progressive_hf.transfer",
                "status": "skipped_failed_source",
                "reason": source_item.status_message,
            }
    else:
        item_report = {
            "index": 0,
            "accepted": projection_accepted,
            "reason": row.reason.decode() if row.reason else None,
            "source_model_identity": source_metadata["model_identity"],
            "target_model_identity": target_metadata["model_identity"],
            "spins": [],
        }
        if projection_accepted:
            item_report.update(
                spins=[
                    {
                        name: getattr(row.spins[spin], name)
                        for name, _ in _fleet_projection_native.Spin._fields_
                    }
                    for spin in range(row.spin_count)
                ],
                projection_owners=["native_cpu_system"] * row.spin_count,
                numeric_workspace_bound_bytes=row.numeric_workspace_bytes,
                source_energy=row.source_energy,
                source_iterations=row.source_iterations,
            )
        projection = {
            "schema": "generativeqc.basis_projection",
            "version": 1,
            "policy": asdict(policy),
            "items": [item_report],
            "seconds": result.projection_seconds,
            "placement": "native progressive HF controller",
            "execution_owner": "native_progressive_hf",
            "status": "accepted" if projection_accepted else "rejected",
            "reason": item_report["reason"],
            "target_verification": "executed",
            "target_results": [
                {
                    "index": 0,
                    "converged": target_item.converged,
                    "status": target_item.status,
                    "energy": target_item.energy if target_item.succeeded else None,
                    "density_rms": (
                        target_item.density_rms if target_item.succeeded else None
                    ),
                    "iterations": target_item.iterations,
                    "fock_builds": target_item.fock_builds,
                    "restart_origin": target_item.restart_origin,
                }
            ],
        }

    physical_audit = None
    physical_audit_error = None
    physical_audit_budget_exhausted = False
    if run_audit:
        if result.audit_status == _AUDIT_SUCCEEDED:
            from .progressive_controller import HFPhysicalResidualAudit

            if result.audit_fock_builds != 1 or not np.isfinite(overlap_buf).all():
                raise RuntimeError("inconsistent native physical audit result receipt")
            operator = canonical_hash(
                {
                    "schema": "generativeqc.hf-physical-audit/v1",
                    "model": problem.model.identity,
                    "provider": problem.provider_identity,
                    "unrestricted": unrestricted,
                    "fitted": fitted_target,
                    "screening": target_calculator._screening_tolerance,
                    "metric_cutoff": (
                        target_calculator._density_fitting_relative_threshold
                        if fitted_target
                        else None
                    ),
                    "precision": "float64",
                }
            )
            execution = canonical_hash(
                {
                    "operator": operator,
                    "backend": target_item.executed_backend,
                    "owner": "native-progressive-hf-v1",
                    "source": library.generativeqc_get_source_identity().decode(),
                    "auxiliary_rank": result.audit_auxiliary_rank,
                }
            )
            physical_audit = HFPhysicalResidualAudit(
                model_identity=problem.model.identity,
                provider_identity=problem.provider_identity,
                operator_identity=operator,
                execution_identity=execution,
                density_sha256=sha256(target_density.tobytes()).hexdigest(),
                overlap_sha256=sha256(overlap_buf.tobytes()).hexdigest(),
                maximum_commutator=result.audit_maximum_commutator,
                rms_commutator=result.audit_rms_commutator,
                fixed_density_energy=result.audit_energy,
                energy_difference=result.audit_energy_difference,
                seconds=result.verification_seconds,
            )
        elif result.audit_status == _AUDIT_BUDGET_EXHAUSTED:
            physical_audit_budget_exhausted = True
            physical_audit_error = (
                result.audit_error.decode()
                if result.audit_error
                else "physical verification host budget exhausted"
            )
        elif result.audit_status == _AUDIT_FAILED:
            physical_audit_error = (
                result.audit_error.decode()
                if result.audit_error
                else "native physical residual audit failed"
            )

    owner_tag = (
        "native-v3-cuda" if target_item.executed_backend == "cuda" else "native-v3-cpu"
    )
    return NativeProgressiveExecution(
        execution_owner=owner_tag,
        source=source_item,
        target=target_item,
        projection=projection,
        target_density=target_density,
        physical_audit=physical_audit,
        physical_audit_error=physical_audit_error,
        physical_audit_budget_exhausted=physical_audit_budget_exhausted,
        source_setup_seconds=result.source_setup_seconds,
        source_execution_seconds=result.source_execution_seconds,
        target_setup_seconds=result.target_setup_seconds,
        projection_seconds=result.projection_seconds,
        target_execution_seconds=result.target_execution_seconds,
        target_cleanup_seconds=result.target_cleanup_seconds,
        source_cleanup_seconds=result.source_cleanup_seconds,
        verification_seconds=result.verification_seconds,
    )


_ADAPTIVE_MAX_SOURCES = 4

_SOURCE_COST_PRESENT = 1 << 0
_SOURCE_ERROR_PRESENT = 1 << 1
_SOURCE_EVIDENCE_OBSERVED = 1 << 2
_SOURCE_CONDITION_PRESENT = 1 << 3

_ADAPTIVE_FOCK_BUDGET_PRESENT = 1 << 0
_ADAPTIVE_COST_BUDGET_PRESENT = 1 << 1
_ADAPTIVE_TARGET_COST_PRESENT = 1 << 2
_ADAPTIVE_START_ACTIVE = 1 << 3

_ADAPTIVE_DECISIONS = {
    0: "target_only",
    1: "single_source",
    2: "promoted_source",
    3: "fallback_target_only",
}

_ADAPTIVE_REASONS = {
    0: "none",
    1: "no_sources",
    2: "tiny_target",
    3: "cost_ratio",
    4: "overlap_conditioning",
    5: "estimator_conditioning",
    6: "budget_exceeded",
    7: "projection_unsupported",
    8: "source_failed",
    9: "projection_rejected",
    10: "stopped_within_hysteresis",
    11: "promoted_beyond_hysteresis",
    12: "promotion_stopped_by_budget",
}

_ADAPTIVE_DISPOSITIONS = {
    0: "not_evaluated",
    1: "skipped_cost",
    2: "skipped_conditioning",
    3: "skipped_budget",
    4: "skipped_unsupported",
    5: "skipped_stopped_earlier",
    6: "executed_seeded_target",
    7: "executed_promoted",
    8: "executed_failed",
    9: "executed_projection_rejected",
}


class _AdaptiveSourceSpecV1(ctypes.Structure):
    """One candidate source stage specification for execute_adaptive_v1."""

    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
        ("context", ctypes.POINTER(_native.ContextDescriptor)),
        ("system", ctypes.c_void_p),
        ("auxiliary", ctypes.c_void_p),
        ("method", ctypes.POINTER(_native.MethodDescriptor)),
        ("estimated_cost_units", ctypes.c_double),
        ("error_estimate", ctypes.c_double),
        ("error_allowance", ctypes.c_double),
        ("estimator_condition", ctypes.c_double),
    ]


class _AdaptiveControlsV1(ctypes.Structure):
    """Caller-owned conditioning, budget, cost, and hysteresis limits."""

    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("minimum_target_ao", ctypes.c_uint32),
        ("maximum_total_iterations", ctypes.c_uint64),
        ("maximum_total_fock_builds", ctypes.c_uint64),
        ("reserved_target_iterations", ctypes.c_uint64),
        ("maximum_estimated_cost_units", ctypes.c_double),
        ("target_estimated_cost_units", ctypes.c_double),
        ("maximum_source_cost_fraction", ctypes.c_double),
        ("maximum_overlap_condition", ctypes.c_double),
        ("maximum_condition_estimate", ctypes.c_double),
        ("enter_ratio", ctypes.c_double),
        ("release_ratio", ctypes.c_double),
        ("promotion_residual_target", ctypes.c_double),
    ]


class _AdaptiveRequestV1(ctypes.Structure):
    """Borrowed descriptors and caller buffers for native adaptive progressive HF."""

    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("source_count", ctypes.c_uint32),
        ("sources", ctypes.POINTER(_AdaptiveSourceSpecV1)),
        ("adaptive_controls", ctypes.POINTER(_AdaptiveControlsV1)),
        ("target_context", ctypes.POINTER(_native.ContextDescriptor)),
        ("target_system", ctypes.c_void_p),
        ("target_auxiliary", ctypes.c_void_p),
        ("target_method", ctypes.POINTER(_native.MethodDescriptor)),
        ("target_coordinates", ctypes.POINTER(ctypes.c_double)),
        ("target_coordinate_count", ctypes.c_uint64),
        ("projection_controls", ctypes.POINTER(_fleet_projection_native.Controls)),
        ("audit_controls", ctypes.POINTER(_hf_physical_native._Controls)),
        ("audit_min_provider_host_bytes", ctypes.c_uint64),
        ("audit_device_budget_bytes", ctypes.c_uint64),
        ("target_forces", ctypes.POINTER(ctypes.c_double)),
        ("target_force_capacity", ctypes.c_uint64),
        ("target_density", ctypes.POINTER(ctypes.c_double)),
        ("target_density_capacity", ctypes.c_uint64),
        ("audit_overlap", ctypes.POINTER(ctypes.c_double)),
        ("audit_overlap_capacity", ctypes.c_uint64),
    ]


class _AdaptiveSourceResultV1(ctypes.Structure):
    """Detached per-candidate source decision, diagnostics, and execution receipt."""

    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("disposition", ctypes.c_uint32),
        ("reason_code", ctypes.c_uint32),
        ("executed", ctypes.c_uint32),
        ("hysteresis_active_after", ctypes.c_uint32),
        ("trial_projection_available", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
        ("ao_count", ctypes.c_uint64),
        ("overlap_condition_number", ctypes.c_double),
        ("relative_cost_ratio", ctypes.c_double),
        ("trial_projection_residual", ctypes.c_double),
        ("decision_ratio", ctypes.c_double),
        ("setup_seconds", ctypes.c_double),
        ("execution_seconds", ctypes.c_double),
        ("projection_seconds", ctypes.c_double),
        ("cleanup_seconds", ctypes.c_double),
        ("stage", _ProgressiveStageResultV1),
        ("projection_item", _fleet_projection_native.Item),
        ("reason_detail", ctypes.c_char * 256),
    ]


class _AdaptiveResultV1(ctypes.Structure):
    """Detached end-to-end adaptive progressive HF receipt."""

    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("decision", ctypes.c_uint32),
        ("reason_code", ctypes.c_uint32),
        ("source_count", ctypes.c_uint32),
        ("executed_source_count", ctypes.c_uint32),
        ("selected_source_index", ctypes.c_int32),
        ("projection_status", ctypes.c_uint32),
        ("audit_status", ctypes.c_uint32),
        ("target_density_retained", ctypes.c_uint32),
        ("target_spin_count", ctypes.c_uint32),
        ("hysteresis_active_final", ctypes.c_uint32),
        ("total_fock_builds_available", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
        ("target_ao_count", ctypes.c_uint64),
        ("total_iterations", ctypes.c_uint64),
        ("total_fock_builds", ctypes.c_uint64),
        ("target_overlap_condition_number", ctypes.c_double),
        ("preflight_seconds", ctypes.c_double),
        ("target_setup_seconds", ctypes.c_double),
        ("final_projection_seconds", ctypes.c_double),
        ("target_execution_seconds", ctypes.c_double),
        ("target_cleanup_seconds", ctypes.c_double),
        ("verification_seconds", ctypes.c_double),
        ("sources", _AdaptiveSourceResultV1 * _ADAPTIVE_MAX_SOURCES),
        ("target", _ProgressiveStageResultV1),
        ("final_projection_item", _fleet_projection_native.Item),
        ("audit_energy", ctypes.c_double),
        ("audit_energy_difference", ctypes.c_double),
        ("audit_maximum_commutator", ctypes.c_double),
        ("audit_rms_commutator", ctypes.c_double),
        ("audit_fock_builds", ctypes.c_uint64),
        ("audit_auxiliary_rank", ctypes.c_uint64),
        ("decision_detail", ctypes.c_char * 512),
        ("audit_error", ctypes.c_char * 512),
        ("error_detail", ctypes.c_char * 512),
    ]


@dataclass(frozen=True)
class NativeAdaptiveProgressiveExecution:
    """Detached outputs from one synchronous native adaptive progressive HF run."""

    execution_owner: str
    decision: str
    reason: str
    decision_detail: str
    selected_source_index: int | None
    hysteresis_active_final: bool
    target_overlap_condition_number: float
    sources: tuple[typing.Any, ...]
    source_records: tuple[dict, ...]
    target: typing.Any
    projection: dict
    target_density: np.ndarray | None
    physical_audit: typing.Any
    physical_audit_error: str | None
    physical_audit_budget_exhausted: bool
    preflight_seconds: float
    target_setup_seconds: float
    final_projection_seconds: float
    target_execution_seconds: float
    target_cleanup_seconds: float
    verification_seconds: float
    total_iterations: int
    total_fock_builds: int | None


def _bind_execute_adaptive_v1(library: typing.Any) -> typing.Any | None:
    func = getattr(library, "generativeqc_progressive_hf_execute_adaptive_v1", None)
    if func is None:
        return None
    func.argtypes = [
        ctypes.POINTER(_AdaptiveRequestV1),
        ctypes.POINTER(_AdaptiveResultV1),
    ]
    func.restype = ctypes.c_int32
    return func


def _require_adaptive_native_calculators(
    source_calculators: tuple,
    target_calculator: typing.Any,
    projection_policy: typing.Any,
) -> typing.Any:
    """Validate built-in Calculator ownership and native adaptive ABI availability."""
    from .calculator import Calculator

    if type(target_calculator) is not Calculator:
        raise TypeError(
            "adaptive progressive HF requires built-in Calculator instances owned by the native controller"
        )
    if target_calculator._method not in (_native.METHOD_RHF, _native.METHOD_UHF):
        raise ValueError("adaptive progressive HF only supports RHF and UHF")
    if target_calculator._device_name not in ("cpu", "cuda"):
        raise ValueError("adaptive progressive HF requires cpu or cuda device")
    if target_calculator._resource_budget is not None:
        raise NotImplementedError(
            "adaptive progressive HF does not support external ResourceBudget leases"
        )
    for source_calc in source_calculators:
        if type(source_calc) is not Calculator:
            raise TypeError(
                "adaptive progressive HF requires built-in Calculator source instances"
            )
        if source_calc._method != target_calculator._method:
            raise ValueError(
                "adaptive source and target calculators must share HF spin method"
            )
        if source_calc._device_name not in ("cpu", "cuda"):
            raise ValueError("adaptive source calculators require cpu or cuda device")
        if source_calc._resource_budget is not None:
            raise NotImplementedError(
                "adaptive progressive HF does not support external ResourceBudget leases"
            )
        if not _same_native_library(source_calc._library, target_calculator._library):
            raise ValueError(
                "adaptive source and target calculators must share the same native library"
            )
    if projection_policy is not None and not _projection_native._supported_policy(
        projection_policy
    ):
        raise TypeError(
            "adaptive progressive HF requires the built-in ProjectionPolicy contract"
        )
    execute = _bind_execute_adaptive_v1(target_calculator._library)
    if execute is None:
        raise RuntimeError(
            "selected native library lacks generativeqc_progressive_hf_execute_adaptive_v1; "
            "install a matching native library"
        )
    return execute


def _extract_source_error_evidence(
    problem: typing.Any, stage: typing.Any
) -> tuple[bool, bool, bool, float, float, float]:
    """Extract dominant actionable error evidence via progressive_policy ranking."""
    from .accuracy import EvidenceKind
    from .progressive_policy import rank_refinement_candidates

    if not stage.error_evidence:
        return (False, False, False, 0.0, 0.0, 0.0)
    candidates = rank_refinement_candidates(problem, stage)
    if not candidates:
        return (False, False, False, 0.0, 0.0, 0.0)
    dominant = candidates[0]
    matches = tuple(
        item
        for item in stage.error_evidence
        if (
            item.scope == problem.accuracy.scope
            and item.source == dominant.source
            and item.observable == dominant.observable
            and item.norm == dominant.norm
            and item.unit == dominant.unit
        )
    )
    if len(matches) != 1:
        raise ValueError("adaptive stage error evidence does not resolve uniquely")
    evidence = matches[0]
    observed = evidence.kind is EvidenceKind.OBSERVED
    cond_present = evidence.condition_estimate is not None
    cond_value = float(evidence.condition_estimate) if cond_present else 0.0
    return (
        True,
        observed,
        cond_present,
        float(dominant.error_value),
        float(dominant.allowance),
        cond_value,
    )


def execute_adaptive_progressive_hf(
    plan: typing.Any,
    source_calculators: tuple,
    target_calculator: typing.Any,
    atoms: tuple,
    *,
    charge: int,
    multiplicity: int,
    compute_forces: bool,
    run_audit: bool,
    projection_policy: ProjectionPolicy | None = None,
) -> NativeAdaptiveProgressiveExecution:
    """Run the bounded adaptive progressive HF controller in one native call."""
    execute = _require_adaptive_native_calculators(
        source_calculators, target_calculator, projection_policy
    )
    library = target_calculator._library
    budget = plan.budget
    adaptive_policy = plan.policy
    problem = plan.problem
    maximum_host_bytes = budget.maximum_host_bytes
    maximum_verification_host_bytes = budget.maximum_verification_host_bytes
    if type(maximum_host_bytes) is not int or not 0 < maximum_host_bytes < 2**64:
        raise ValueError("maximum_host_bytes must be a positive 64-bit integer")
    if run_audit and (
        type(maximum_verification_host_bytes) is not int
        or not 0 < maximum_verification_host_bytes < 2**64
    ):
        raise ValueError("maximum verification host bytes must be positive")
    policy = (
        ProjectionPolicy(maximum_ao=sys.maxsize)
        if projection_policy is None
        else projection_policy
    )

    source_metadatas = tuple(
        calc.basis_metadata(atoms, charge=charge, multiplicity=multiplicity)
        for calc in source_calculators
    )
    target_metadata = target_calculator.basis_metadata(
        atoms, charge=charge, multiplicity=multiplicity
    )
    unrestricted = target_calculator._method == _native.METHOD_UHF
    spins = 2 if unrestricted else 1
    n_target = _ao_count(target_calculator, atoms)
    natoms = len(atoms)

    audit_min_provider_bytes = 0
    if run_audit and (
        target_calculator._initial_guess is not None
        or target_calculator._device_name == "cuda"
    ):
        try:
            plan_est = target_calculator.estimate_resources(
                [atoms], charges=[charge], multiplicities=[multiplicity]
            )
            audit_min_provider_bytes = int(plan_est.peak_bytes["host"])
        except NotImplementedError:
            audit_min_provider_bytes = 0

    target_ctx_desc = target_calculator._context_descriptor()
    coords = np.ascontiguousarray([atom.position for atom in atoms], dtype=np.float64)
    coords_flat = coords.reshape(-1)
    forces_buf = (
        np.empty((natoms, 3), dtype=np.float64)
        if compute_forces
        else np.empty(0, dtype=np.float64)
    )
    density_buf = np.empty((spins, n_target, n_target), dtype=np.float64)
    overlap_buf = (
        np.empty((n_target, n_target), dtype=np.float64)
        if run_audit
        else np.empty(0, dtype=np.float64)
    )

    projection_controls = _fleet_projection_native.Controls(
        ctypes.sizeof(_fleet_projection_native.Controls),
        _native.ABI_VERSION,
        0,
        0,
        min(policy.maximum_ao, (1 << 64) - 1),
        maximum_host_bytes,
        policy.relative_threshold,
        policy.validation_tolerance,
        policy.maximum_residual,
    )
    fitted_target = (
        target_calculator._density_fitting_mode != _native.DENSITY_FITTING_NONE
    )
    audit_controls = _hf_physical_native._Controls(
        ctypes.sizeof(_hf_physical_native._Controls),
        _native.ABI_VERSION,
        int(unrestricted),
        int(fitted_target),
        target_calculator._diis_history,
        0,
        maximum_verification_host_bytes if run_audit else 1,
        target_calculator._screening_tolerance,
        target_calculator._density_fitting_relative_threshold,
    )

    adaptive_flags = 0
    if budget.maximum_total_fock_builds is not None:
        adaptive_flags |= _ADAPTIVE_FOCK_BUDGET_PRESENT
    if budget.maximum_estimated_cost_units is not None:
        adaptive_flags |= _ADAPTIVE_COST_BUDGET_PRESENT
    if plan.target_stage.estimated_cost_units is not None:
        adaptive_flags |= _ADAPTIVE_TARGET_COST_PRESENT
    if adaptive_policy.start_active:
        adaptive_flags |= _ADAPTIVE_START_ACTIVE

    adaptive_controls = _AdaptiveControlsV1(
        struct_size=ctypes.sizeof(_AdaptiveControlsV1),
        abi_version=_native.ABI_VERSION,
        flags=adaptive_flags,
        minimum_target_ao=adaptive_policy.minimum_target_ao,
        maximum_total_iterations=budget.maximum_total_iterations,
        maximum_total_fock_builds=(
            0
            if budget.maximum_total_fock_builds is None
            else budget.maximum_total_fock_builds
        ),
        reserved_target_iterations=adaptive_policy.reserved_target_iterations,
        maximum_estimated_cost_units=(
            0.0
            if budget.maximum_estimated_cost_units is None
            else budget.maximum_estimated_cost_units
        ),
        target_estimated_cost_units=(
            0.0
            if plan.target_stage.estimated_cost_units is None
            else plan.target_stage.estimated_cost_units
        ),
        maximum_source_cost_fraction=adaptive_policy.maximum_source_cost_fraction,
        maximum_overlap_condition=adaptive_policy.maximum_overlap_condition,
        maximum_condition_estimate=adaptive_policy.maximum_condition_estimate,
        enter_ratio=adaptive_policy.enter_ratio,
        release_ratio=adaptive_policy.release_ratio,
        promotion_residual_target=adaptive_policy.promotion_residual_target,
    )

    meta_ctx = ctypes.c_void_p()
    target_sys = ctypes.c_void_p()
    target_aux = ctypes.c_void_p()
    source_handles: list[ctypes.c_void_p] = []
    source_ctx_descs: list[_native.ContextDescriptor] = []
    source_method_descs: list[_native.MethodDescriptor] = []

    _native.check(
        library,
        library.generativeqc_context_create(
            ctypes.byref(target_ctx_desc), ctypes.byref(meta_ctx)
        ),
    )
    try:
        source_specs_array = (_AdaptiveSourceSpecV1 * len(source_calculators))()
        for idx, (src_calc, src_stage) in enumerate(
            zip(source_calculators, plan.source_stages, strict=True)
        ):
            src_ctx_desc = src_calc._context_descriptor()
            source_ctx_descs.append(src_ctx_desc)
            src_sys = src_calc._create_native_system(
                meta_ctx, atoms, charge, multiplicity
            )
            source_handles.append(src_sys)
            src_aux = ctypes.c_void_p()
            if src_calc._auxiliary_basis is not None:
                src_aux = src_calc._create_native_system(
                    meta_ctx, atoms, charge, multiplicity, src_calc._auxiliary_basis
                )
                source_handles.append(src_aux)
            src_method_desc = src_calc._method_descriptor(
                src_aux if src_aux.value else None, systems=(atoms,)
            )
            source_method_descs.append(src_method_desc)
            (
                err_present,
                ev_observed,
                cond_present,
                err_val,
                err_allow,
                cond_val,
            ) = _extract_source_error_evidence(problem, src_stage)
            src_flags = 0
            if src_stage.estimated_cost_units is not None:
                src_flags |= _SOURCE_COST_PRESENT
            if err_present:
                src_flags |= _SOURCE_ERROR_PRESENT
            if ev_observed:
                src_flags |= _SOURCE_EVIDENCE_OBSERVED
            if cond_present:
                src_flags |= _SOURCE_CONDITION_PRESENT
            source_specs_array[idx] = _AdaptiveSourceSpecV1(
                struct_size=ctypes.sizeof(_AdaptiveSourceSpecV1),
                abi_version=_native.ABI_VERSION,
                flags=src_flags,
                reserved=0,
                context=ctypes.pointer(source_ctx_descs[-1]),
                system=src_sys,
                auxiliary=src_aux if src_aux.value else None,
                method=ctypes.pointer(source_method_descs[-1]),
                estimated_cost_units=(
                    0.0
                    if src_stage.estimated_cost_units is None
                    else src_stage.estimated_cost_units
                ),
                error_estimate=err_val,
                error_allowance=err_allow,
                estimator_condition=cond_val,
            )

        target_sys = target_calculator._create_native_system(
            meta_ctx, atoms, charge, multiplicity
        )
        if target_calculator._auxiliary_basis is not None:
            target_aux = target_calculator._create_native_system(
                meta_ctx,
                atoms,
                charge,
                multiplicity,
                target_calculator._auxiliary_basis,
            )
        target_method_desc = target_calculator._method_descriptor(
            target_aux if target_aux.value else None, systems=(atoms,)
        )

        flags = (_FLAG_COMPUTE_TARGET_FORCES if compute_forces else 0) | (
            _FLAG_RUN_PHYSICAL_AUDIT if run_audit else 0
        )
        request = _AdaptiveRequestV1(
            struct_size=ctypes.sizeof(_AdaptiveRequestV1),
            abi_version=_native.ABI_VERSION,
            flags=flags,
            source_count=len(source_calculators),
            sources=(
                ctypes.cast(source_specs_array, ctypes.POINTER(_AdaptiveSourceSpecV1))
                if source_calculators
                else None
            ),
            adaptive_controls=ctypes.pointer(adaptive_controls),
            target_context=ctypes.pointer(target_ctx_desc),
            target_system=target_sys,
            target_auxiliary=target_aux if target_aux.value else None,
            target_method=ctypes.pointer(target_method_desc),
            target_coordinates=coords_flat.ctypes.data_as(
                ctypes.POINTER(ctypes.c_double)
            ),
            target_coordinate_count=coords_flat.size,
            projection_controls=ctypes.pointer(projection_controls),
            audit_controls=ctypes.pointer(audit_controls) if run_audit else None,
            audit_min_provider_host_bytes=audit_min_provider_bytes,
            audit_device_budget_bytes=(
                target_calculator._density_fitting_memory_budget_bytes or 0
            ),
            target_forces=(
                forces_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
                if compute_forces
                else None
            ),
            target_force_capacity=forces_buf.size if compute_forces else 0,
            target_density=density_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            target_density_capacity=density_buf.size,
            audit_overlap=(
                overlap_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
                if run_audit
                else None
            ),
            audit_overlap_capacity=overlap_buf.size if run_audit else 0,
        )
        result = _AdaptiveResultV1(
            struct_size=ctypes.sizeof(_AdaptiveResultV1),
            abi_version=_native.ABI_VERSION,
        )
        status = execute(ctypes.byref(request), ctypes.byref(result))
        if status != _native.STATUS_SUCCESS:
            detail = result.error_detail.decode() if result.error_detail else ""
            message = detail or status_message(library, status)
            error_cls = {
                _native.STATUS_INVALID_ARGUMENT: ValueError,
                _native.STATUS_NOT_IMPLEMENTED: NotImplementedError,
                _native.STATUS_OUT_OF_MEMORY: MemoryError,
            }.get(status, RuntimeError)
            raise error_cls(message)
    finally:
        for handle in (target_aux, target_sys):
            if handle.value:
                library.generativeqc_system_destroy(handle)
        for handle in reversed(source_handles):
            if handle.value:
                library.generativeqc_system_destroy(handle)
        if meta_ctx.value:
            library.generativeqc_context_destroy(meta_ctx)

    decision_name = _ADAPTIVE_DECISIONS.get(result.decision)
    reason_name = _ADAPTIVE_REASONS.get(result.reason_code)
    if decision_name is None or reason_name is None:
        raise RuntimeError(
            "native adaptive progressive HF controller returned an unknown decision code"
        )
    selected_idx = (
        None if result.selected_source_index < 0 else int(result.selected_source_index)
    )
    projection_accepted = result.projection_status == _PROJECTION_ACCEPTED

    decoded_sources: list[typing.Any] = []
    source_records: list[dict] = []
    for idx in range(len(source_calculators)):
        src_out = result.sources[idx]
        disp_name = _ADAPTIVE_DISPOSITIONS.get(src_out.disposition, "unknown")
        src_reason = _ADAPTIVE_REASONS.get(src_out.reason_code, "unknown")
        if src_out.executed:
            src_item = _stage_to_batch_item(
                library,
                source_calculators[idx],
                src_out.stage,
                atoms=atoms,
                charge=charge,
                multiplicity=multiplicity,
                basis_metadata=source_metadatas[idx],
                forces=None,
                projection_accepted=bool(src_out.projection_item.accepted),
            )
        else:
            src_item = None
        decoded_sources.append(src_item)
        source_records.append(
            {
                "index": idx,
                "stage_id": plan.source_stages[idx].stage_id,
                "disposition": disp_name,
                "reason": src_reason,
                "reason_detail": (
                    src_out.reason_detail.decode() if src_out.reason_detail else ""
                ),
                "executed": bool(src_out.executed),
                "ao_count": int(src_out.ao_count),
                "overlap_condition_number": float(src_out.overlap_condition_number),
                "relative_cost_ratio": float(src_out.relative_cost_ratio),
                "trial_projection_residual": (
                    float(src_out.trial_projection_residual)
                    if src_out.trial_projection_available
                    else None
                ),
                "decision_ratio": float(src_out.decision_ratio),
                "hysteresis_active_after": bool(src_out.hysteresis_active_after),
                "setup_seconds": float(src_out.setup_seconds),
                "execution_seconds": float(src_out.execution_seconds),
                "projection_seconds": float(src_out.projection_seconds),
                "cleanup_seconds": float(src_out.cleanup_seconds),
            }
        )

    target_forces = forces_buf.copy() if compute_forces else None
    target_item = _stage_to_batch_item(
        library,
        target_calculator,
        result.target,
        atoms=atoms,
        charge=charge,
        multiplicity=multiplicity,
        basis_metadata=target_metadata,
        forces=target_forces,
        projection_accepted=projection_accepted,
    )
    target_density = (
        _immutable(density_buf.copy()) if result.target_density_retained else None
    )

    row = result.final_projection_item
    if result.projection_status == _PROJECTION_NOT_ATTEMPTED:
        projection: dict = {
            "schema": "generativeqc.progressive_hf.transfer",
            "status": "not_attempted",
            "reason": (
                result.decision_detail.decode() if result.decision_detail else None
            ),
        }
    elif result.projection_status == _PROJECTION_SKIPPED_FAILED_SOURCE:
        projection = {
            "schema": "generativeqc.progressive_hf.transfer",
            "status": "skipped_failed_source",
            "reason": row.reason.decode() if row.reason else "source stage failed",
        }
    else:
        src_meta = (
            source_metadatas[selected_idx]
            if selected_idx is not None
            else source_metadatas[-1]
        )
        item_report: dict = {
            "index": 0,
            "accepted": projection_accepted,
            "reason": row.reason.decode() if row.reason else None,
            "source_model_identity": src_meta["model_identity"],
            "target_model_identity": target_metadata["model_identity"],
            "spins": [],
        }
        if projection_accepted:
            item_report.update(
                spins=[
                    {
                        name: getattr(row.spins[spin], name)
                        for name, _ in _fleet_projection_native.Spin._fields_
                    }
                    for spin in range(row.spin_count)
                ],
                projection_owners=["native_cpu_system"] * row.spin_count,
                numeric_workspace_bound_bytes=row.numeric_workspace_bytes,
                source_energy=row.source_energy,
                source_iterations=row.source_iterations,
            )
        projection = {
            "schema": "generativeqc.basis_projection",
            "version": 1,
            "policy": asdict(policy),
            "items": [item_report],
            "seconds": result.final_projection_seconds,
            "placement": "native adaptive progressive HF controller",
            "execution_owner": "native_adaptive_progressive_hf",
            "status": "accepted" if projection_accepted else "rejected",
            "reason": item_report["reason"],
            "target_verification": "executed",
        }

    physical_audit = None
    physical_audit_error = None
    physical_audit_budget_exhausted = False
    if run_audit:
        if result.audit_status == _AUDIT_SUCCEEDED:
            from .progressive_controller import HFPhysicalResidualAudit

            if result.audit_fock_builds != 1 or not np.isfinite(overlap_buf).all():
                raise RuntimeError("inconsistent native physical audit result receipt")
            operator = canonical_hash(
                {
                    "schema": "generativeqc.hf-physical-audit/v1",
                    "model": problem.model.identity,
                    "provider": problem.provider_identity,
                    "unrestricted": unrestricted,
                    "fitted": fitted_target,
                    "screening": target_calculator._screening_tolerance,
                    "metric_cutoff": (
                        target_calculator._density_fitting_relative_threshold
                        if fitted_target
                        else None
                    ),
                    "precision": "float64",
                }
            )
            execution = canonical_hash(
                {
                    "operator": operator,
                    "backend": target_item.executed_backend,
                    "owner": "native-adaptive-progressive-hf-v1",
                    "source": library.generativeqc_get_source_identity().decode(),
                    "auxiliary_rank": result.audit_auxiliary_rank,
                }
            )
            physical_audit = HFPhysicalResidualAudit(
                model_identity=problem.model.identity,
                provider_identity=problem.provider_identity,
                operator_identity=operator,
                execution_identity=execution,
                density_sha256=sha256(target_density.tobytes()).hexdigest(),
                overlap_sha256=sha256(overlap_buf.tobytes()).hexdigest(),
                maximum_commutator=result.audit_maximum_commutator,
                rms_commutator=result.audit_rms_commutator,
                fixed_density_energy=result.audit_energy,
                energy_difference=result.audit_energy_difference,
                seconds=result.verification_seconds,
            )
        elif result.audit_status == _AUDIT_BUDGET_EXHAUSTED:
            physical_audit_budget_exhausted = True
            physical_audit_error = (
                result.audit_error.decode()
                if result.audit_error
                else "physical verification host budget exhausted"
            )
        elif result.audit_status == _AUDIT_FAILED:
            physical_audit_error = (
                result.audit_error.decode()
                if result.audit_error
                else "native physical residual audit failed"
            )

    owner_tag = (
        "native-adaptive-v1-cuda"
        if target_item.executed_backend == "cuda"
        else "native-adaptive-v1-cpu"
    )
    return NativeAdaptiveProgressiveExecution(
        execution_owner=owner_tag,
        decision=decision_name,
        reason=reason_name,
        decision_detail=(
            result.decision_detail.decode() if result.decision_detail else ""
        ),
        selected_source_index=selected_idx,
        hysteresis_active_final=bool(result.hysteresis_active_final),
        target_overlap_condition_number=float(result.target_overlap_condition_number),
        sources=tuple(decoded_sources),
        source_records=tuple(source_records),
        target=target_item,
        projection=projection,
        target_density=target_density,
        physical_audit=physical_audit,
        physical_audit_error=physical_audit_error,
        physical_audit_budget_exhausted=physical_audit_budget_exhausted,
        preflight_seconds=float(result.preflight_seconds),
        target_setup_seconds=float(result.target_setup_seconds),
        final_projection_seconds=float(result.final_projection_seconds),
        target_execution_seconds=float(result.target_execution_seconds),
        target_cleanup_seconds=float(result.target_cleanup_seconds),
        verification_seconds=float(result.verification_seconds),
        total_iterations=int(result.total_iterations),
        total_fock_builds=(
            int(result.total_fock_builds)
            if result.total_fock_builds_available
            else None
        ),
    )
