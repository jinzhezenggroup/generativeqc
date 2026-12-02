"""Typed transport for the independent native CPU fixed-density HF audit.

Missing protocols and unsupported metadata domains return None before execution.
An admitted native failure never retries Python scientific orchestration.
"""

from __future__ import annotations

import ctypes as ct
import time
import typing
from hashlib import sha256

import numpy as np

from . import _native
from .profiles import canonical_hash


class _Controls(ct.Structure):
    _fields_ = [
        ("struct_size", ct.c_uint32),
        ("abi_version", ct.c_uint32),
        ("unrestricted", ct.c_uint32),
        ("density_fitted", ct.c_uint32),
        ("diis_history", ct.c_uint32),
        ("reserved", ct.c_uint32),
        ("maximum_host_bytes", ct.c_uint64),
        ("screening_tolerance", ct.c_double),
        ("metric_relative_threshold", ct.c_double),
    ]


class _Capacity(ct.Structure):
    _fields_ = [
        ("struct_size", ct.c_uint32),
        ("abi_version", ct.c_uint32),
        *[
            (name, ct.c_uint64)
            for name in (
                "ao_count",
                "spin_count",
                "density_count",
                "overlap_count",
                "provider_bytes",
                "workspace_bytes",
                "required_host_bytes",
            )
        ],
    ]


class _Result(ct.Structure):
    _fields_ = [
        ("struct_size", ct.c_uint32),
        ("abi_version", ct.c_uint32),
        ("overlap", ct.POINTER(ct.c_double)),
        ("overlap_capacity", ct.c_uint64),
        *[
            (name, ct.c_double)
            for name in (
                "energy",
                "energy_difference",
                "maximum_commutator",
                "rms_commutator",
            )
        ],
        ("fock_builds", ct.c_uint64),
        ("auxiliary_rank", ct.c_uint64),
    ]


def _bind(library: typing.Any) -> bool:
    query = getattr(library, "generativeqc_hf_physical_audit_cpu_query_v1", None)
    execute = getattr(library, "generativeqc_hf_physical_audit_cpu_v1", None)
    if query is None or execute is None:
        return False
    query.argtypes = [
        ct.c_void_p,
        ct.c_void_p,
        ct.POINTER(_Controls),
        ct.POINTER(_Capacity),
    ]
    query.restype = ct.c_int32
    execute.argtypes = [
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
        ct.POINTER(_Controls),
        ct.POINTER(ct.c_double),
        ct.c_uint64,
        ct.c_double,
        ct.POINTER(_Result),
    ]
    execute.restype = ct.c_int32
    return True


def _bind_v2(library: typing.Any) -> bool:
    query = getattr(library, "generativeqc_hf_physical_audit_query_v2", None)
    execute = getattr(library, "generativeqc_hf_physical_audit_v2", None)
    if query is None or execute is None:
        return False
    query.argtypes = [
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
        ct.POINTER(_Controls),
        ct.c_uint64,
        ct.POINTER(_Capacity),
    ]
    query.restype = ct.c_int32
    execute.argtypes = [
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
        ct.POINTER(_Controls),
        ct.c_uint64,
        ct.c_uint64,
        ct.POINTER(ct.c_double),
        ct.c_uint64,
        ct.c_double,
        ct.POINTER(_Result),
    ]
    execute.restype = ct.c_int32
    return True


def _check(library: typing.Any, status: int, context: typing.Any = None) -> None:
    if not status:
        return
    detail = library.generativeqc_context_get_last_detail(context) if context else None
    message = (detail or library.generativeqc_status_message(status)).decode()
    error = {1: ValueError, 3: NotImplementedError, 7: MemoryError}.get(
        status, RuntimeError
    )
    raise error(message)


def owns_admission(calculator: typing.Any, maximum_host_bytes: int) -> bool:
    """Recognize the plain HF fleet budget already included in native capacity.

    Preliminary guesses can add charges to the historic front-end plan even
    though the fixed-density audit never uses a guess. Keep that admission for
    those targets and for custom calculators, rather than weakening their cap.
    """
    from .calculator import Calculator

    if (
        type(calculator) is not Calculator
        or calculator._device_name != "cpu"
        or calculator._method not in (_native.METHOD_RHF, _native.METHOD_UHF)
        or calculator._density_fitting_mode
        not in (_native.DENSITY_FITTING_NONE, _native.DENSITY_FITTING_CPU_REFERENCE)
        or calculator._initial_guess is not None
        or not 0 < maximum_host_bytes < 2**63
        or not 0 <= calculator._diis_history < 2**32
    ):
        return False
    library = calculator._library
    version = getattr(library, "generativeqc_cpu_resource_inventory_version_v1", None)
    if version is None or not hasattr(library, "generativeqc_resource_hf_cpu_fleet_v1"):
        return False
    version.argtypes, version.restype = [], ct.c_int
    return version() == 1 and _bind(library)


def audit(
    problem: typing.Any,
    calculator: typing.Any,
    atoms: typing.Any,
    density: np.ndarray,
    target_energy: float,
    *,
    charge: int,
    multiplicity: int,
    maximum_host_bytes: int,
) -> typing.Any:
    """Return native observations, or None only for an unadmitted native domain.

    Native capacity gates the complete plain-HF fleet and verification workspace
    before provider construction. Additional front-end reservations, if any,
    must already have been checked by the caller.
    Array copies here provide immutable input and detached presentation only.
    """
    library = getattr(calculator, "_library", None)
    device_name = getattr(calculator, "_device_name", None)
    use_v2 = device_name == "cuda" and library is not None and _bind_v2(library)
    use_v1 = device_name == "cpu" and library is not None and _bind(library)
    if not (use_v1 or use_v2):
        return None
    if not 0 < maximum_host_bytes < 2**64 or not 0 <= calculator._diis_history < 2**32:
        return None
    from .progressive_controller import HFPhysicalResidualAudit

    started = time.perf_counter()
    unrestricted = problem.model.method == "uhf"
    fitted = calculator._density_fitting_mode != _native.DENSITY_FITTING_NONE
    request = _Controls(
        ct.sizeof(_Controls),
        _native.ABI_VERSION,
        unrestricted,
        fitted,
        calculator._diis_history,
        0,
        maximum_host_bytes,
        calculator._screening_tolerance,
        calculator._density_fitting_relative_threshold,
    )
    context, system, auxiliary = ct.c_void_p(), ct.c_void_p(), ct.c_void_p()
    _native.check(
        library,
        library.generativeqc_context_create(
            ct.byref(calculator._context_descriptor()), ct.byref(context)
        ),
    )
    try:
        system = calculator._create_native_system(context, atoms, charge, multiplicity)
        if fitted and calculator._auxiliary_basis is not None:
            auxiliary = calculator._create_native_system(
                context, atoms, charge, multiplicity, calculator._auxiliary_basis
            )
        capacity = _Capacity(ct.sizeof(_Capacity), _native.ABI_VERSION)
        if use_v2:
            status = library.generativeqc_hf_physical_audit_query_v2(
                context, system, auxiliary, ct.byref(request), 0, ct.byref(capacity)
            )
        else:
            status = library.generativeqc_hf_physical_audit_cpu_query_v1(
                system, auxiliary, ct.byref(request), ct.byref(capacity)
            )
        if status == _native.STATUS_NOT_IMPLEMENTED:
            return None
        _check(library, status)
        if capacity.required_host_bytes > maximum_host_bytes:
            raise MemoryError("native physical verification exceeds host budget")
        n, spins = capacity.ao_count, 2 if unrestricted else 1
        if (capacity.spin_count, capacity.density_count, capacity.overlap_count) != (
            spins,
            spins * n * n,
            n * n,
        ):
            raise RuntimeError("inconsistent native physical audit shape receipt")
        if np.iscomplexobj(density) or density.shape != (spins, n, n):
            raise ValueError("physical audit requires real spin-major square density")
        owned_density = np.array(density, dtype=np.float64, order="C", copy=True)
        overlap = np.empty((n, n), dtype=np.float64)
        result = _Result(
            ct.sizeof(_Result),
            _native.ABI_VERSION,
            overlap.ctypes.data_as(ct.POINTER(ct.c_double)),
            overlap.size,
        )
        if use_v2:
            device_budget = calculator._density_fitting_memory_budget_bytes or 0
            status = library.generativeqc_hf_physical_audit_v2(
                context,
                system,
                auxiliary,
                ct.byref(request),
                device_budget,
                0,
                owned_density.ctypes.data_as(ct.POINTER(ct.c_double)),
                owned_density.size,
                target_energy,
                ct.byref(result),
            )
        else:
            status = library.generativeqc_hf_physical_audit_cpu_v1(
                context,
                system,
                auxiliary,
                ct.byref(request),
                owned_density.ctypes.data_as(ct.POINTER(ct.c_double)),
                owned_density.size,
                target_energy,
                ct.byref(result),
            )
        _check(library, status, context)
        if result.fock_builds != 1 or not np.isfinite(overlap).all():
            raise RuntimeError("inconsistent native physical audit result receipt")
        # This versioned identity binds the requested physical model and actual
        # native consumer. It deliberately does not masquerade as the old grid
        # packing identity, since this path creates no AO-grid packing owner.
        operator = canonical_hash(
            {
                "schema": "generativeqc.hf-physical-audit/v1",
                "model": problem.model.identity,
                "provider": problem.provider_identity,
                "unrestricted": unrestricted,
                "fitted": fitted,
                "screening": request.screening_tolerance,
                "metric_cutoff": request.metric_relative_threshold if fitted else None,
                "precision": "float64",
            }
        )
        execution = canonical_hash(
            {
                "operator": operator,
                "backend": device_name,
                "owner": (
                    "native-physical-audit-v2" if use_v2 else "native-physical-audit-v1"
                ),
                "source": library.generativeqc_get_source_identity().decode(),
                "auxiliary_rank": result.auxiliary_rank,
            }
        )
        observations = {
            "model_identity": problem.model.identity,
            "provider_identity": problem.provider_identity,
            "operator_identity": operator,
            "execution_identity": execution,
            "density_sha256": sha256(owned_density.tobytes()).hexdigest(),
            "overlap_sha256": sha256(overlap.tobytes()).hexdigest(),
            "maximum_commutator": result.maximum_commutator,
            "rms_commutator": result.rms_commutator,
            "fixed_density_energy": result.energy,
            "energy_difference": result.energy_difference,
        }
    finally:
        if auxiliary:
            library.generativeqc_system_destroy(auxiliary)
        if system:
            library.generativeqc_system_destroy(system)
        library.generativeqc_context_destroy(context)
    # Include metadata-owner destruction as well as native provider cleanup in
    # the detached audit duration; the enclosing endpoint also times this scope.
    return HFPhysicalResidualAudit(
        **observations, seconds=time.perf_counter() - started
    )
