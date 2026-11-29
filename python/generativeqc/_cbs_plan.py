"""Transport native CBS plans, schedules and completed component observables."""

from __future__ import annotations

import ctypes
import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from . import _native


class _Descriptor(ctypes.Structure):
    """Copied scientific extrapolation inputs; no runtime resources are owned."""

    _fields_ = [
        (name, ctypes.c_uint32)
        for name in (
            "struct_size",
            "abi_version",
            "low_cardinal",
            "high_cardinal",
            "hf_extrapolation",
            "reserved",
        )
    ] + [(name, ctypes.c_double) for name in ("correlation_exponent", "hf_exponent")]


class _Plan(ctypes.Structure):
    """Complete ABI receipt; coefficient order is the public native contract."""

    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("hf_weights", ctypes.c_double * 2),
        ("mp2_weights", ctypes.c_double * 2),
        ("coefficients", ctypes.c_double * 6),
    ]


@dataclass(frozen=True)
class CBSPlan:
    """Detached native coefficients, not a convergence or observable certificate."""

    hf_weights: tuple[float, float]
    mp2_weights: tuple[float, float]
    coefficients: tuple[float, ...]


class _ScheduleDescriptor(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("basis_identity", ctypes.c_char_p * 3),
        ("spin_channels", ctypes.c_uint32),
        ("fitted", ctypes.c_uint32),
        ("fitted_reference", ctypes.c_uint32),
    ]


class _ScheduledComponent(ctypes.Structure):
    _fields_ = [
        ("method", ctypes.c_int32),
        ("role_mask", ctypes.c_uint32),
        ("coefficient", ctypes.c_double),
    ]


class _ScheduledGroup(ctypes.Structure):
    _fields_ = [
        ("basis_slot", ctypes.c_uint32),
        ("component_count", ctypes.c_uint32),
        ("density_fitting", ctypes.c_int32),
        ("components", _ScheduledComponent * 3),
    ]


class _Schedule(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("correction_slot", ctypes.c_uint32),
        ("group_count", ctypes.c_uint32),
        ("groups", _ScheduledGroup * 3),
    ]


class _GroupInput(ctypes.Structure):
    _fields_ = [
        ("system", ctypes.c_void_p),
        ("method", ctypes.POINTER(_native.MethodDescriptor)),
    ]


class _ExecutionDescriptor(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("schedule", ctypes.POINTER(_ScheduleDescriptor)),
        ("extrapolation", ctypes.POINTER(_Plan)),
        ("groups", ctypes.POINTER(_GroupInput)),
        ("group_count", ctypes.c_size_t),
        ("properties", ctypes.c_uint32),
        ("maximum_staging_bytes", ctypes.c_uint64),
        ("device_resources", ctypes.c_void_p),
    ]


class _ComponentSummary(ctypes.Structure):
    _fields_ = [
        ("method", ctypes.c_int32),
        ("basis_slot", ctypes.c_uint32),
        ("iterations", ctypes.c_uint32),
        ("executed_backend", ctypes.c_int32),
        ("energy", ctypes.c_double),
        ("energy_change", ctypes.c_double),
        ("density_rms", ctypes.c_double),
    ]


class _GroupDiagnostic(ctypes.Structure):
    _fields_ = [
        ("elapsed_seconds", ctypes.c_double),
        ("primary_correlation", _native.CorrelationDiagnostic),
        ("mp2_companion", _native.CorrelationDiagnostic),
        ("cc_performance", _native.CcPerformanceDiagnostic),
        ("scf", _native.ScfDiagnostic),
        ("initial_guess", _native.InitialGuessDiagnosticDescriptor),
        ("precision", _native.PrecisionProvenance),
        ("precision_work", _native.PrecisionWorkDetail),
        ("precision_work_status", ctypes.c_int32),
        ("precision_work_events", ctypes.POINTER(_native.PrecisionWorkEvent)),
        ("precision_work_operators", ctypes.POINTER(_native.PrecisionOperatorRecord)),
        ("incremental_direct_jk", _native.IncrementalDirectJkDiagnostic),
        ("cc_precision_status", ctypes.c_int32),
        ("cc_precision", ctypes.c_uint64 * 6),
        ("df_response_status", ctypes.c_int32),
        ("df_response_counters", ctypes.c_uint64 * 12),
        ("df_response_seconds", ctypes.c_double * 3),
        ("gradient_precision_status", ctypes.c_int32),
        ("gradient_precision", ctypes.c_uint64 * 10),
    ]


class _ExecutionResult(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("energy", ctypes.c_double * 4),
        ("components", _ComponentSummary * 6),
        ("force_blocks", ctypes.POINTER(ctypes.c_double)),
        ("force_capacity", ctypes.c_size_t),
        ("staging_bytes", ctypes.c_uint64),
        ("group_count", ctypes.c_uint32),
        ("groups", _GroupDiagnostic * 3),
    ]


@dataclass(frozen=True)
class CBSScheduledComponent:
    """One native method and the CBS observable roles it supplies."""

    method: str
    roles: tuple[int, ...]
    coefficient: float


@dataclass(frozen=True)
class CBSScheduledGroup:
    """One basis slot and its primary-first native component order."""

    basis_slot: int
    density_fitting: str
    components: tuple[CBSScheduledComponent, ...]


@dataclass(frozen=True)
class NativeCbsComponentResult:
    """Detached native summary for one of the six observable roles."""

    method: int
    basis_slot: int
    iterations: int
    executed_backend: int
    energy: float
    energy_change: float
    density_rms: float

    @property
    def method_name(self) -> str | None:
        """Return the schedule's canonical spelling for this receipt method."""
        return _METHOD_NAMES.get(self.method)


@dataclass(frozen=True)
class NativeCbsGroupResult:
    """Diagnostics copied before the native owner for one basis group closes."""

    elapsed_seconds: float
    primary_correlation: _native.CorrelationDiagnostic | None
    mp2_companion: _native.CorrelationDiagnostic | None
    cc_performance: _native.CcPerformanceDiagnostic | None
    scf: _native.ScfDiagnostic | None
    initial_guess: _native.InitialGuessDiagnosticDescriptor | None
    precision: _native.PrecisionProvenance | None
    precision_work: _native.PrecisionWorkDetail | None
    precision_work_status: int
    precision_work_events: tuple[_native.PrecisionWorkEvent, ...]
    precision_work_operators: tuple[_native.PrecisionOperatorRecord, ...]
    incremental_direct_jk: _native.IncrementalDirectJkDiagnostic | None
    cc_precision_status: int
    cc_precision: tuple[int, ...]
    df_response_status: int
    df_response_counters: tuple[int, ...]
    df_response_seconds: tuple[float, ...]
    gradient_precision_status: int
    gradient_precision: tuple[int, ...]


@dataclass(frozen=True)
class NativeCbsExecution:
    """Fully detached CBS execution result with owned Python force storage."""

    energies: tuple[float, ...]
    components: tuple[NativeCbsComponentResult, ...]
    forces: np.ndarray | None
    staging_bytes: int
    groups: tuple[NativeCbsGroupResult, ...]


_METHOD_NAMES = {
    _native.METHOD_RHF: "rhf",
    _native.METHOD_UHF: "uhf",
    _native.METHOD_MP2: "mp2",
    _native.METHOD_UMP2: "ump2",
    _native.METHOD_RCCSD_T: "ccsd(t)",
    _native.METHOD_DF_RCCSD_T: "df-ccsd(t)",
    _native.METHOD_UCCSD_T: "uccsd(t)",
}
_FITTING_NAMES = {
    _native.DENSITY_FITTING_NONE: "none",
    _native.DENSITY_FITTING_CUDA: "cuda",
    _native.DENSITY_FITTING_CORRELATION_CUDA: "correlation_cuda",
    _native.DENSITY_FITTING_FULL_CUDA: "full_cuda",
}


def native_cbs_schedule(
    library: Any,
    plan: CBSPlan,
    basis_identities: tuple[str, str, str],
    *,
    unrestricted: bool,
    fitted: bool,
    fitted_reference: bool = False,
) -> tuple[int, tuple[CBSScheduledGroup, ...]]:
    """Require the selected native owner to group every CBS observable role."""
    query = getattr(library, "generativeqc_cbs_schedule_query_v1", None)
    if query is None:
        raise RuntimeError("CBS requires the selected native schedule owner")
    query.argtypes = [
        ctypes.POINTER(_ScheduleDescriptor),
        ctypes.POINTER(_Plan),
        ctypes.POINTER(_Schedule),
    ]
    query.restype = ctypes.c_int
    identities = tuple(identity.encode("ascii") for identity in basis_identities)
    descriptor = _ScheduleDescriptor(
        ctypes.sizeof(_ScheduleDescriptor),
        _native.ABI_VERSION,
        (ctypes.c_char_p * 3)(*identities),
        2 if unrestricted else 1,
        int(fitted),
        int(fitted_reference),
    )
    plan_wire = _Plan(
        ctypes.sizeof(_Plan),
        _native.ABI_VERSION,
        (ctypes.c_double * 2)(*plan.hf_weights),
        (ctypes.c_double * 2)(*plan.mp2_weights),
        (ctypes.c_double * 6)(*plan.coefficients),
    )
    receipt = _Schedule(ctypes.sizeof(_Schedule), _native.ABI_VERSION)
    status = query(
        ctypes.byref(descriptor), ctypes.byref(plan_wire), ctypes.byref(receipt)
    )
    if status != _native.STATUS_SUCCESS:
        raise RuntimeError(
            f"selected native CBS schedule rejected the request: {status}"
        )

    correction_slot = basis_identities.index(basis_identities[2])
    expected_groups = 3 if correction_slot == 2 else 2
    if (
        receipt.struct_size != ctypes.sizeof(_Schedule)
        or receipt.abi_version != _native.ABI_VERSION
        or receipt.correction_slot != correction_slot
        or receipt.group_count != expected_groups
    ):
        raise RuntimeError("invalid native CBS schedule receipt")

    groups = []
    occupied_roles = 0
    for slot, group in enumerate(receipt.groups[: receipt.group_count]):
        fitting = _FITTING_NAMES.get(group.density_fitting)
        if (
            fitting is None
            or group.basis_slot != slot
            or not 2 <= group.component_count <= 3
        ):
            raise RuntimeError("invalid native CBS schedule group")
        components = []
        seen_methods = set()
        for component in group.components[: group.component_count]:
            method = _METHOD_NAMES.get(component.method)
            mask = component.role_mask
            if (
                method is None
                or method in seen_methods
                or not 0 < mask < (1 << 6)
                or occupied_roles & mask
                or not math.isfinite(component.coefficient)
            ):
                raise RuntimeError("invalid native CBS schedule component")
            roles = tuple(role for role in range(6) if mask & (1 << role))
            seen_methods.add(method)
            occupied_roles |= mask
            components.append(
                CBSScheduledComponent(method, roles, component.coefficient)
            )
        groups.append(CBSScheduledGroup(slot, fitting, tuple(components)))
    if occupied_roles != (1 << 6) - 1:
        raise RuntimeError("incomplete native CBS schedule")
    return correction_slot, tuple(groups)


def native_cbs_execute(
    library: Any,
    context: ctypes.c_void_p,
    plan: CBSPlan,
    basis_identities: tuple[str, str, str],
    groups: tuple[tuple[ctypes.c_void_p, _native.MethodDescriptor], ...],
    *,
    unrestricted: bool,
    fitted: bool,
    fitted_reference: bool = False,
    force_atom_count: int = 0,
    device_resources: ctypes.c_void_p | None = None,
) -> NativeCbsExecution:
    """Submit borrowed system/method descriptors to one native CBS transaction."""
    execute = getattr(library, "generativeqc_cbs_execute_v1", None)
    if execute is None:
        raise RuntimeError("CBS requires the selected native execution owner")
    release = getattr(library, "generativeqc_cbs_execution_result_release_v1", None)
    if release is None:
        raise RuntimeError("CBS requires native diagnostic-row ownership support")
    execute.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_ExecutionDescriptor),
        ctypes.POINTER(_ExecutionResult),
    ]
    execute.restype = ctypes.c_int
    identities = tuple(identity.encode("ascii") for identity in basis_identities)
    schedule = _ScheduleDescriptor(
        ctypes.sizeof(_ScheduleDescriptor),
        _native.ABI_VERSION,
        (ctypes.c_char_p * 3)(*identities),
        2 if unrestricted else 1,
        int(fitted),
        int(fitted_reference),
    )
    plan_wire = _Plan(
        ctypes.sizeof(_Plan),
        _native.ABI_VERSION,
        (ctypes.c_double * 2)(*plan.hf_weights),
        (ctypes.c_double * 2)(*plan.mp2_weights),
        (ctypes.c_double * 6)(*plan.coefficients),
    )
    inputs = (_GroupInput * len(groups))(
        *(_GroupInput(system, ctypes.pointer(method)) for system, method in groups)
    )
    forces = (
        np.empty((10, force_atom_count, 3), dtype=np.float64)
        if force_atom_count
        else None
    )
    staging_bytes = (
        14 * force_atom_count * 3 * ctypes.sizeof(ctypes.c_double)
        if force_atom_count
        else 0
    )
    request = _ExecutionDescriptor(
        ctypes.sizeof(_ExecutionDescriptor),
        _native.ABI_VERSION,
        ctypes.pointer(schedule),
        ctypes.pointer(plan_wire),
        inputs,
        len(inputs),
        _native.PROPERTY_ENERGY | (_native.PROPERTY_FORCES if force_atom_count else 0),
        staging_bytes,
        device_resources,
    )
    result = _ExecutionResult(ctypes.sizeof(_ExecutionResult), _native.ABI_VERSION)
    if forces is not None:
        result.force_blocks = forces.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        result.force_capacity = forces.size
    execute.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_ExecutionDescriptor),
        ctypes.POINTER(_ExecutionResult),
    ]
    execute.restype = ctypes.c_int
    release.argtypes = [ctypes.POINTER(_ExecutionResult)]
    release.restype = ctypes.c_int
    try:
        _native.check(
            library,
            execute(context, ctypes.byref(request), ctypes.byref(result)),
            context=context,
        )
        if (
            result.struct_size != ctypes.sizeof(_ExecutionResult)
            or result.abi_version != _native.ABI_VERSION
            or result.group_count != len(groups)
            or result.staging_bytes != staging_bytes
        ):
            raise RuntimeError("invalid native CBS execution receipt")
        components = tuple(
            NativeCbsComponentResult(
                item.method,
                item.basis_slot,
                item.iterations,
                item.executed_backend,
                item.energy,
                item.energy_change,
                item.density_rms,
            )
            for item in result.components
        )
        group_results = []
        for item in result.groups[: result.group_count]:
            event_count = int(item.precision_work.event_count)
            operator_count = int(item.precision_work.operator_count)
            if item.precision_work_status not in (
                _native.STATUS_SUCCESS,
                _native.STATUS_NOT_IMPLEMENTED,
                _native.STATUS_PRECISION_UNAVAILABLE,
            ):
                raise RuntimeError("native CBS precision-work query failed")
            if item.precision_work_status == _native.STATUS_SUCCESS:
                if (
                    (event_count and not item.precision_work_events)
                    or (operator_count and not item.precision_work_operators)
                    or (not event_count and item.precision_work_events)
                    or (not operator_count and item.precision_work_operators)
                ):
                    raise RuntimeError("native CBS precision-work rows are missing")
                if (
                    item.precision_work.struct_size
                    != ctypes.sizeof(_native.PrecisionWorkDetail)
                    or item.precision_work.abi_version != _native.ABI_VERSION
                ):
                    raise RuntimeError("invalid native CBS precision-work descriptor")
            elif (
                event_count
                or operator_count
                or item.precision_work_events
                or item.precision_work_operators
            ):
                raise RuntimeError(
                    "native CBS returned rows without a successful status"
                )
            events = tuple(
                _native.PrecisionWorkEvent.from_buffer_copy(
                    bytes(item.precision_work_events[index])
                )
                for index in range(event_count)
            )
            operators = tuple(
                _native.PrecisionOperatorRecord.from_buffer_copy(
                    bytes(item.precision_work_operators[index])
                )
                for index in range(operator_count)
            )
            if any(
                event.struct_size != ctypes.sizeof(_native.PrecisionWorkEvent)
                or event.abi_version != _native.ABI_VERSION
                for event in events
            ) or any(
                operator.struct_size != ctypes.sizeof(_native.PrecisionOperatorRecord)
                or operator.abi_version != _native.ABI_VERSION
                for operator in operators
            ):
                raise RuntimeError("invalid native CBS precision-work row header")
            if item.gradient_precision_status not in (
                _native.STATUS_SUCCESS,
                _native.STATUS_NOT_IMPLEMENTED,
                _native.STATUS_PRECISION_UNAVAILABLE,
            ):
                raise RuntimeError("native CBS gradient-precision query failed")
            if item.cc_precision_status not in (
                _native.STATUS_SUCCESS,
                _native.STATUS_NOT_IMPLEMENTED,
                _native.STATUS_PRECISION_UNAVAILABLE,
            ) or item.df_response_status not in (
                _native.STATUS_SUCCESS,
                _native.STATUS_NOT_IMPLEMENTED,
                _native.STATUS_PRECISION_UNAVAILABLE,
            ):
                raise RuntimeError("native CBS returned an invalid diagnostic status")
            group_results.append(
                NativeCbsGroupResult(
                    item.elapsed_seconds,
                    _copy_diagnostic(item.primary_correlation),
                    _copy_diagnostic(item.mp2_companion),
                    _copy_diagnostic(item.cc_performance),
                    _copy_diagnostic(item.scf),
                    _copy_diagnostic(item.initial_guess),
                    _copy_diagnostic(item.precision),
                    _copy_diagnostic(item.precision_work),
                    item.precision_work_status,
                    events,
                    operators,
                    _copy_diagnostic(item.incremental_direct_jk),
                    item.cc_precision_status,
                    tuple(item.cc_precision),
                    item.df_response_status,
                    tuple(item.df_response_counters),
                    tuple(item.df_response_seconds),
                    item.gradient_precision_status,
                    tuple(item.gradient_precision),
                )
            )
        return NativeCbsExecution(
            tuple(result.energy),
            components,
            None if forces is None else forces.copy(),
            result.staging_bytes,
            tuple(group_results),
        )
    finally:
        _native.check(library, release(ctypes.byref(result)))


def _copy_diagnostic(value: ctypes.Structure) -> Any:
    """Detach one fixed-size diagnostic, preserving unavailable as ``None``."""
    if not getattr(value, "struct_size", 0):
        return None
    if value.abi_version != _native.ABI_VERSION:
        raise RuntimeError("invalid native CBS diagnostic ABI version")
    return type(value).from_buffer_copy(bytes(value))


_DoublePointer = ctypes.POINTER(ctypes.c_double)


class _Observables(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("energy", ctypes.c_double * 6),
        ("forces", _DoublePointer * 6),
        ("force_count", ctypes.c_size_t),
    ]


class _Composition(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("energy", ctypes.c_double * 4),
        ("force_blocks", _DoublePointer),
        ("force_capacity", ctypes.c_size_t),
    ]


class NativeCbsComposer:
    """Use the selected plan and library for every completed CBS replay."""

    def __init__(self, library: ctypes.CDLL, plan: CBSPlan) -> None:
        compose = getattr(library, "generativeqc_cbs_compose_v1", None)
        if compose is None:
            raise RuntimeError("CBS requires the selected native composition owner")
        compose.argtypes = [
            ctypes.POINTER(_Plan),
            ctypes.POINTER(_Observables),
            ctypes.POINTER(_Composition),
        ]
        compose.restype = ctypes.c_int
        self._library = library
        self._compose = compose
        self._plan = _Plan(
            ctypes.sizeof(_Plan),
            _native.ABI_VERSION,
            (ctypes.c_double * 2)(*plan.hf_weights),
            (ctypes.c_double * 2)(*plan.mp2_weights),
            (ctypes.c_double * 6)(*plan.coefficients),
        )

    def __call__(
        self, energies: tuple[float, ...], forces: tuple[np.ndarray | None, ...] | None
    ) -> tuple[tuple[float, ...], np.ndarray | None]:
        """Return total/HF/MP2-correlation/delta blocks without Python arithmetic."""
        inputs = _Observables(ctypes.sizeof(_Observables), _native.ABI_VERSION)
        output = _Composition(ctypes.sizeof(_Composition), _native.ABI_VERSION)
        inputs.energy[:] = energies
        blocks = None
        if forces is not None:
            if len(forces) != 6 or forces[0] is None:
                raise ValueError("CBS composition requires six matching force blocks")
            shape = forces[0].shape
            if any(item is None or item.shape != shape for item in forces):
                raise ValueError("CBS composition requires six matching force blocks")
            arrays = tuple(
                np.require(item, dtype=np.float64, requirements=("C", "A"))
                for item in forces
            )
            inputs.force_count = arrays[0].size
            inputs.forces[:] = [item.ctypes.data_as(_DoublePointer) for item in arrays]
            blocks = np.empty((4, *arrays[0].shape), dtype=np.float64)
            output.force_blocks = blocks.ctypes.data_as(_DoublePointer)
            output.force_capacity = blocks.size
        _native.check(
            self._library,
            self._compose(
                ctypes.byref(self._plan), ctypes.byref(inputs), ctypes.byref(output)
            ),
        )
        return tuple(output.energy), blocks


def native_cbs_plan(
    library: Any,
    low: int,
    high: int,
    correlation_exponent: float,
    hf_exponent: float,
    hf_extrapolation: str,
) -> CBSPlan:
    """Require the caller's selected owner; never calculate fallback coefficients."""
    if hf_extrapolation not in ("exponential", "highest"):
        raise ValueError("hf_extrapolation must be 'exponential' or 'highest'")
    query = getattr(library, "generativeqc_cbs_extrapolation_query_v1", None)
    if query is None:
        raise RuntimeError("CBS requires the selected native extrapolation plan query")
    query.argtypes = [ctypes.POINTER(_Descriptor), ctypes.POINTER(_Plan)]
    query.restype = ctypes.c_int
    descriptor = _Descriptor(
        ctypes.sizeof(_Descriptor),
        _native.ABI_VERSION,
        low,
        high,
        int(hf_extrapolation == "highest"),
        0,
        correlation_exponent,
        hf_exponent,
    )
    output = _Plan(ctypes.sizeof(_Plan), _native.ABI_VERSION)
    status = query(ctypes.byref(descriptor), ctypes.byref(output))
    if status == _native.STATUS_INVALID_ARGUMENT:
        raise ValueError(
            "CBS extrapolation parameters produce singular or nonfinite weights"
        )
    _native.check(library, status)
    if (
        output.struct_size < ctypes.sizeof(_Plan)
        or output.abi_version != _native.ABI_VERSION
        or not all(
            math.isfinite(value)
            for value in (*output.hf_weights, *output.mp2_weights, *output.coefficients)
        )
    ):
        raise RuntimeError("native CBS extrapolation returned an invalid receipt")
    return CBSPlan(
        tuple(output.hf_weights), tuple(output.mp2_weights), tuple(output.coefficients)
    )
