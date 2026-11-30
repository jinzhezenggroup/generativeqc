"""MP2-assisted canonical CCSD(T)/CBS energy and analytic forces.

Only component orchestration and result presentation live here.
Electronic energies, forces and focal-point composition come from native owners;
reference packages and numerical differentiation are not production consumers.
"""

from __future__ import annotations

import ctypes
import math
import threading
import time
import typing
from dataclasses import asdict, dataclass, field
from types import MappingProxyType

import numpy as np

from . import _native
from ._api_types import Atom, Result
from ._cbs_plan import (
    NativeCbsComposer,
    native_cbs_execute,
    native_cbs_plan,
    native_cbs_schedule,
)
from ._model_resolution import snapshot_basis
from ._precision_work import (
    decode_gradient_precision,
    decode_precision_provenance,
    decode_precision_work,
    merge_precision_work,
    unsupported_precision_work,
)
from ._result_translation import (
    backend_name,
    cc_performance_result_from_diagnostic,
    correlation_result_from_diagnostic,
)
from .basis import BasisSet
from .calculator import Calculator
from .ecp import resolve_ecp
from .elements import checked_integer, electron_state
from .initial_guess import decode_initial_guess_diagnostic

if typing.TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence
    from pathlib import Path

    from .precision_policy import PrecisionPolicy


_COMPONENT_ROLES = (
    "hf_low",
    "hf_high",
    "mp2_low",
    "mp2_high",
    "correction_ccsdt",
    "correction_mp2",
)


def _basis_snapshot(basis: BasisSet | str | Path) -> BasisSet:
    """Keep file identities and representations; named bases use spherical AOs."""
    representation = (
        "spherical" if isinstance(basis, str) and not basis.endswith(".json") else None
    )
    record = snapshot_basis(basis, representation)
    if not isinstance(record, BasisSet):
        raise TypeError("CBS requires a named basis, canonical basis file or BasisSet")
    if any(
        element.nuclear_charge != element.atomic_number for element in record.elements
    ):
        raise NotImplementedError("CCSD(T)/CBS requires standard nuclear charges")
    return record


def _native_group_precision(diagnostic: typing.Any) -> dict | None:
    """Decode every detached precision row before the native result is released."""
    aggregate = (
        decode_precision_provenance(diagnostic.precision)
        if diagnostic.precision is not None
        else None
    )
    if diagnostic.precision_work_status == _native.STATUS_SUCCESS:
        if diagnostic.precision_work is None:
            raise RuntimeError("CBS omitted its successful precision-work descriptor")
        detail = decode_precision_work(
            diagnostic.precision_work,
            diagnostic.precision_work_events,
            diagnostic.precision_work_operators,
        )
    elif diagnostic.precision_work_status == _native.STATUS_NOT_IMPLEMENTED:
        detail = unsupported_precision_work()
    elif diagnostic.precision_work_status == _native.STATUS_PRECISION_UNAVAILABLE:
        detail = None
    else:
        raise RuntimeError("CBS returned an invalid precision-work status")
    report = merge_precision_work(aggregate, detail)
    if diagnostic.gradient_precision_status == _native.STATUS_SUCCESS:
        report = {
            **(report or {}),
            "gradient": decode_gradient_precision(diagnostic.gradient_precision),
        }
    elif diagnostic.gradient_precision_status not in (
        _native.STATUS_NOT_IMPLEMENTED,
        _native.STATUS_PRECISION_UNAVAILABLE,
    ):
        raise RuntimeError("CBS returned an invalid gradient-precision status")
    return report


def _native_incremental_direct_jk(diagnostic: typing.Any) -> dict | None:
    """Decode a copied incremental-JK record, or preserve unavailable as None."""
    value = diagnostic.incremental_direct_jk
    if value is None:
        return None
    return {
        "policy_version": value.policy_version,
        "requested": bool(value.requested),
        "active": bool(value.active),
        "quartet_work_counters_valid": bool(value.quartet_work_counters_valid),
        **{
            field: getattr(value, field)
            for field in (
                "anchor_full_builds",
                "delta_builds",
                "periodic_rebuilds",
                "bypass_full_builds",
                "post_scf_full_builds",
                "anchor_updates",
                "max_abs_delta_density",
                "full_candidate_shell_quartets",
                "full_rejected_shell_quartets",
                "full_admitted_shell_quartets",
                "full_admitted_quartet_tiles",
                "delta_candidate_shell_quartets",
                "delta_rejected_shell_quartets",
                "delta_admitted_shell_quartets",
                "delta_admitted_quartet_tiles",
            )
        },
    }


@dataclass(frozen=True)
class CBSBasis:
    """An owned basis record with an explicitly declared cardinal number.

    Declare 2/3/4 for a DZ/TZ/QZ member of one consistent basis family. The
    cardinal number is a scientific input, not inferred from the number of AOs
    or a filename. Arbitrary local records are allowed for qualification, but
    the caller remains responsible for choosing a meaningful extrapolation
    family. No basis download or reference-package lookup occurs.
    """

    basis: BasisSet | str | Path
    cardinal: int

    def __post_init__(self) -> None:
        """Validate the cardinal number and snapshot local orbital/ECP data."""
        cardinal = checked_integer(
            self.cardinal, "CBS cardinal number", low=2, high=100
        )
        object.__setattr__(self, "cardinal", cardinal)
        object.__setattr__(self, "basis", _basis_snapshot(self.basis))


@dataclass(frozen=True)
class CBSComponent:
    """One completed native endpoint; equal method/basis roles execute once."""

    roles: tuple[str, ...]
    method: str
    basis_identity: str
    coefficient: float
    result: Result
    elapsed_seconds: float


@dataclass(frozen=True)
class CBSResult:
    """Complete focal-point output in Hartree and Hartree/Bohr.

    ``energy = hf_energy + mp2_correlation_energy + delta_ccsdt_energy``;
    forces use the identical, geometry-independent weights. Components retain
    native convergence/resource/response diagnostics after their owners close.
    This is an explicitly approximate CCSD(T)/CBS model, not direct CCSD(T)
    extrapolation or a certified basis-set error estimate. ``convergence``
    records selected stopping limits; it does not estimate observable errors.
    """

    energy: float
    forces: np.ndarray | None
    hf_energy: float
    mp2_correlation_energy: float
    delta_ccsdt_energy: float
    hf_forces: np.ndarray | None
    mp2_correlation_forces: np.ndarray | None
    delta_ccsdt_forces: np.ndarray | None
    hf_weights: tuple[float, float]
    mp2_weights: tuple[float, float]
    components: tuple[CBSComponent, ...]
    converged: bool
    executed_backend: str
    basis_metadata: dict[str, typing.Any]
    endpoint_seconds: float
    execution_groups: tuple[dict[str, typing.Any], ...]
    convergence: dict[str, typing.Any] = field(default_factory=dict)


def _uses_native_conventional_cbs(
    workflow: CCSDTCBSCalculator,
    options: Mapping[str, typing.Any],
    schedule: tuple[typing.Any, ...],
) -> bool:
    """Select native conventional CBS without an external resource contract."""
    return (
        workflow.hf_reference == "exact"
        and not workflow._auxiliary_bases
        and options.get("resource_budget") is None
        and all(group.density_fitting == "none" for group in schedule)
    )


def _execute_native_cbs(
    workflow: CCSDTCBSCalculator,
    geometry: tuple[Atom, ...],
    *,
    charge: int,
    multiplicity: int,
    forces_requested: bool,
    options: Mapping[str, typing.Any],
    convergence: dict[str, typing.Any],
    schedule: tuple[typing.Any, ...],
    basis_slots: tuple[BasisSet, BasisSet, BasisSet],
    started: float,
) -> CBSResult:
    """Run one admitted native transaction using the requested backend."""
    unrestricted = multiplicity != 1
    calculators = []
    for group in schedule:
        basis = basis_slots[group.basis_slot]
        group_options = dict(options)
        auxiliary_basis = workflow._auxiliary_bases.get(basis.identity)
        if auxiliary_basis is not None:
            group_options["density_fitting"] = group.density_fitting
            group_options["auxiliary_basis"] = auxiliary_basis
        calculator = Calculator(
            method=group.components[0].method,
            basis=basis,
            device=workflow.device,
            device_id=workflow.device_id,
            precision="fp64",
            **group_options,
        )
        calculator._preflight_hf_basis(geometry, compute_forces=forces_requested)
        calculators.append(calculator)

    library = calculators[0]._library
    context = ctypes.c_void_p()
    systems = []
    auxiliaries = []
    group_inputs = []
    try:
        descriptor = calculators[0]._context_descriptor()
        _native.check(
            library,
            library.generativeqc_context_create(
                ctypes.byref(descriptor), ctypes.byref(context)
            ),
        )
        for calculator, group in zip(calculators, schedule, strict=True):
            # Separate ctypes wrappers can share one loaded native library.
            if calculator._library._handle != library._handle:
                raise RuntimeError(
                    "CBS group calculators selected different native libraries"
                )
            system = calculator._create_native_system(
                context, geometry, charge, multiplicity
            )
            systems.append(system)
            auxiliary = None
            if calculator._auxiliary_basis is not None:
                auxiliary = calculator._create_native_system(
                    context,
                    geometry,
                    charge,
                    multiplicity,
                    calculator._auxiliary_basis,
                )
                auxiliaries.append(auxiliary)
            method = calculator._method_descriptor(auxiliary, systems=(geometry,))
            group_inputs.append((system, method))
        basis_identities = tuple(basis.identity for basis in basis_slots)
        native_result = native_cbs_execute(
            library,
            context,
            workflow._plan,
            basis_identities,
            tuple(group_inputs),
            unrestricted=unrestricted,
            fitted=bool(workflow._auxiliary_bases),
            fitted_reference=workflow.hf_reference == "df",
            force_atom_count=len(geometry) if forces_requested else 0,
        )
    finally:
        for auxiliary in reversed(auxiliaries):
            library.generativeqc_system_destroy(auxiliary)
        for system in reversed(systems):
            library.generativeqc_system_destroy(system)
        if context.value:
            library.generativeqc_context_destroy(context)
        for calculator in calculators:
            calculator.clear_cache()

    expected_backend = "cuda" if workflow.device == "cuda" else "cpu_reference"
    if len(native_result.groups) != len(schedule) or len(native_result.components) != 6:
        raise RuntimeError("native CBS transaction returned an incomplete schedule")
    if not all(math.isfinite(value) for value in native_result.energies):
        raise RuntimeError(
            "native CBS transaction returned a nonfinite composite energy"
        )
    force_blocks = native_result.forces
    if forces_requested and (
        force_blocks is None
        or force_blocks.shape != (10, len(geometry), 3)
        or not np.all(np.isfinite(force_blocks))
    ):
        raise RuntimeError("native CBS transaction returned invalid force blocks")
    if not forces_requested and force_blocks is not None:
        raise RuntimeError("energy-only native CBS returned force storage")

    completed_roles: dict[int, Result] = {}
    components: list[CBSComponent] = []
    execution_groups = []
    for slot, (group, calculator, diagnostic) in enumerate(
        zip(schedule, calculators, native_result.groups, strict=True)
    ):
        if (
            not math.isfinite(diagnostic.elapsed_seconds)
            or diagnostic.elapsed_seconds < 0
        ):
            raise RuntimeError("native CBS returned an invalid group duration")
        primary_method = group.components[0].method
        methods = tuple(item.method for item in group.components)
        execution_groups.append(
            {
                "basis_identity": basis_slots[group.basis_slot].identity,
                "primary": primary_method,
                "methods": tuple(sorted(methods)),
                "elapsed_seconds": diagnostic.elapsed_seconds,
            }
        )
        for scheduled_component in group.components:
            summary = native_result.components[scheduled_component.roles[0]]
            if (
                summary.method_name != scheduled_component.method
                or summary.basis_slot != slot
                or backend_name(summary.executed_backend) != expected_backend
                or not math.isfinite(summary.energy)
            ):
                raise RuntimeError(
                    "native CBS component summary disagrees with its schedule"
                )
            component_forces = (
                force_blocks[4 + scheduled_component.roles[0]].copy()
                if force_blocks is not None
                else None
            )
            is_primary = scheduled_component.method == primary_method
            correlation_diagnostic = (
                diagnostic.primary_correlation
                if is_primary
                else diagnostic.mp2_companion
                if scheduled_component.method in ("mp2", "ump2")
                else None
            )
            correlation = (
                correlation_result_from_diagnostic(correlation_diagnostic)
                if correlation_diagnostic is not None
                else None
            )
            cc_performance = None
            if (
                is_primary
                and scheduled_component.method in ("ccsd(t)", "uccsd(t)")
                and diagnostic.cc_performance is not None
            ):
                precision = (
                    tuple(diagnostic.cc_precision)
                    if diagnostic.cc_precision_status == _native.STATUS_SUCCESS
                    else None
                )
                response = (
                    (
                        tuple(diagnostic.df_response_counters),
                        tuple(diagnostic.df_response_seconds),
                    )
                    if diagnostic.df_response_status == _native.STATUS_SUCCESS
                    else None
                )
                cc_performance = cc_performance_result_from_diagnostic(
                    diagnostic.cc_performance,
                    cc_precision=precision,
                    df_response=response,
                )
            scf = diagnostic.scf if is_primary else None
            initial_guess = (
                decode_initial_guess_diagnostic(diagnostic.initial_guess)
                if is_primary and diagnostic.initial_guess is not None
                else None
            )
            result = Result(
                energy=summary.energy,
                forces=component_forces,
                converged=True,
                iterations=summary.iterations,
                energy_change=summary.energy_change,
                density_rms=summary.density_rms,
                executed_backend=expected_backend,
                basis_metadata=(
                    calculator.basis_metadata(
                        geometry, charge=charge, multiplicity=multiplicity
                    )
                    if is_primary
                    else {}
                ),
                accuracy=(
                    calculator._accuracy_assessment(
                        geometry, charge, multiplicity, True
                    )
                    if is_primary
                    else None
                ),
                precision=_native_group_precision(diagnostic) if is_primary else None,
                incremental_direct_jk=(
                    _native_incremental_direct_jk(diagnostic) if is_primary else None
                ),
                correlation=correlation,
                cc_performance=cc_performance,
                physical_residual_rms=(
                    scf.physical_residual_rms if scf is not None else None
                ),
                initial_guess=initial_guess,
            )
            for role_index in scheduled_component.roles:
                role = _COMPONENT_ROLES[role_index]
                if not result.converged or not math.isfinite(result.energy):
                    raise RuntimeError(f"CBS {role} returned an invalid native result")
                if forces_requested and (
                    result.forces is None
                    or result.forces.shape != (len(geometry), 3)
                    or not np.all(np.isfinite(result.forces))
                ):
                    raise RuntimeError(f"CBS {role} returned invalid analytic forces")
                completed_roles[role_index] = result
            components.append(
                CBSComponent(
                    tuple(
                        _COMPONENT_ROLES[index] for index in scheduled_component.roles
                    ),
                    scheduled_component.method,
                    basis_slots[group.basis_slot].identity,
                    scheduled_component.coefficient,
                    result,
                    diagnostic.elapsed_seconds,
                )
            )

    if set(completed_roles) != set(range(len(_COMPONENT_ROLES))):
        raise RuntimeError("native CBS schedule omitted an observable role")
    energy, hf_energy, mp2_energy, delta_energy = native_result.energies
    forces = force_blocks[0].copy() if force_blocks is not None else None
    hf_forces = force_blocks[1].copy() if force_blocks is not None else None
    mp2_forces = force_blocks[2].copy() if force_blocks is not None else None
    delta_forces = force_blocks[3].copy() if force_blocks is not None else None
    lambda_request = "fp64" if forces_requested else "not_requested"
    return CBSResult(
        energy,
        forces,
        hf_energy,
        mp2_energy,
        delta_energy,
        hf_forces,
        mp2_forces,
        delta_forces,
        workflow.hf_weights,
        workflow.mp2_weights,
        tuple(components),
        True,
        expected_backend,
        {
            "mp2": [
                {
                    "identity": item.basis.identity,
                    "name": item.basis.name,
                    "cardinal": item.cardinal,
                }
                for item in workflow.mp2_bases
            ],
            "correction": {
                "identity": workflow.correction_basis.identity,
                "name": workflow.correction_basis.name,
            },
            "representation": workflow.mp2_bases[0].basis.representation,
            "hf_extrapolation": workflow.hf_extrapolation,
            "hf_exponent": workflow.hf_exponent,
            "correlation_exponent": workflow.correlation_exponent,
            "frozen_core": 0,
            "ecp_core_electrons": tuple(
                workflow.mp2_bases[0]
                .basis.by_element[atom.atomic_number]
                .ecp_core_electrons
                for atom in geometry
            ),
            "density_fitting": bool(workflow._auxiliary_bases),
            "hf_reference": workflow.hf_reference,
            "spin_reference": "uhf" if unrestricted else "rhf",
            "charge": charge,
            "multiplicity": multiplicity,
            "auxiliary_basis_identities": {
                identity: basis.identity
                for identity, basis in workflow._auxiliary_bases.items()
            },
        },
        time.perf_counter() - started,
        tuple(execution_groups),
        {
            **convergence,
            "arithmetic_request": "fp64",
            "preconvergence_fallback": None,
            "preconvergence_selection": "fp64",
            "arithmetic": "fp64",
            "lambda_arithmetic_request": lambda_request,
            "lambda_arithmetic": lambda_request,
            "limits": dict(convergence["limits"]),
            "budget": dict(convergence["budget"]) if convergence["budget"] else None,
            "component_budget": dict(convergence["component_budget"])
            if convergence["component_budget"]
            else None,
        },
    )


class CCSDTCBSCalculator:
    """Basis-grouped native MP2-assisted CCSD(T)/CBS E+F workflow.

    The model is HF(limit) + MP2-correlation(limit) + [CCSD(T)-MP2](small).
    MP2 correlation uses ``X**(-correlation_exponent)``. HF uses a fixed
    ``exp(-hf_exponent * X)`` model, or the highest-basis HF when explicitly
    selecting ``hf_extrapolation="highest"``. Exponents are model inputs and
    are never fitted to the current geometry.

    All components use FP64 references: RHF for singlets and
    UHF for higher multiplicities. Open-shell energy and analytic-force endpoints
    support CPU/CUDA and explicit fitted operators, within native resource admission.
    Explicit auxiliary
    bases default to correlation-only DF-MP2 and DF-CCSD(T). ``hf_reference="df"``
    instead uses that same auxiliary basis for stationary RI-JK, its orbital
    response and its metric/center derivatives. Choose a basis suitable for
    both JK and correlation fitting; an MP2-fit label alone does not certify
    HF accuracy. This explicit model choice never changes on resource refusal.
    Scalar ECPs must match across orbital bases for every atom in the geometry.
    All remaining valence electrons are correlated; frozen core is not substituted.
    Native backend/basis/force and complete memory-admission checks still apply.

    Same-basis components share one native HF reference and correlation source.
    Native retained storage is released after each basis group, even on failure.
    Thus the workflow does not retain several basis-dependent CUDA owners at
    once. ``calculator_options`` supplies common SCF/CC/resource controls;
    budgets remain native endpoint budgets, not a total process-RSS bound.
    ``policy="standard"`` selects budget-scaled convergence, including force
    response. ``tight`` retains the original strict stopping limits; ``fp64``
    additionally keeps FP64 preconvergence. ``fast`` supplies Standard's default
    allowance; either preset accepts an explicit target budget.
    ``preconvergence`` independently selects bounded auxiliary
    warmup for CUDA DF-CCSD/Lambda. Final residual checks and response remain
    FP64. It preserves explicit tighter SCF/CC controls. The returned
    convergence metadata describes stopping limits, not measured error bounds.
    Calls on one workflow are serialized. Use separate workflows for concurrency.
    """

    def __init__(
        self,
        mp2_bases: Sequence[CBSBasis],
        *,
        correction_basis: BasisSet | str | Path | None = None,
        auxiliary_bases: Sequence[BasisSet | str | Path] | None = None,
        correction_auxiliary_basis: BasisSet | str | Path | None = None,
        hf_reference: str = "exact",
        device: str = "cpu",
        device_id: int = 0,
        correlation_exponent: float = 3.0,
        hf_extrapolation: str = "exponential",
        hf_exponent: float = 1.63,
        calculator_options: Mapping[str, typing.Any] | None = None,
        policy: PrecisionPolicy | str = "standard",
        preconvergence: str = "auto",
    ) -> None:
        """Bind basis/cardinal snapshots and the shared correlation Hamiltonian.

        Supplying two auxiliary bases selects fitted correlation for both MP2
        and CCSD(T), retaining conventional HF references. CPU native CBS
        execution currently admits this model for unrestricted UHF/UMP2/UCCSD(T)
        groups only; restricted and fitted-HF CPU CBS remain unimplemented. A
        distinct correction basis requires its own explicit auxiliary basis.
        Equal orbital bases must use the same auxiliary snapshot within this model.
        ``hf_reference="df"`` selects full DF rather than a DF initial guess;
        the supplied auxiliary snapshots then serve both JK and correlation.
        ``preconvergence`` selects bounded DF-CCSD/Lambda auxiliary warmup
        independently of final stopping limits: ``mixed``, ``fp64`` or ``auto``.
        Auto uses native shape admission on supported fitted CUDA owners;
        older libraries retain their legacy schedule. The ``fp64`` policy
        keeps FP64 warmup.
        """
        from .precision_policy import PrecisionPolicy

        if isinstance(policy, str):
            policy = PrecisionPolicy(policy)
        if not isinstance(policy, PrecisionPolicy):
            raise TypeError("CBS policy must be a PrecisionPolicy or preset name")
        if (
            policy.profile not in ("standard", "tight", "fp64", "fast")
            or policy.target is not None
        ):
            raise NotImplementedError(
                "CBS supports standard/tight/fp64/fast without target audits"
            )
        self.policy = policy
        if preconvergence not in ("auto", "fp64", "mixed"):
            raise ValueError("CBS preconvergence must be auto/fp64/mixed")
        if policy.profile == "fp64" and preconvergence == "mixed":
            raise ValueError("fp64 policy cannot request mixed preconvergence")
        self.preconvergence = preconvergence
        bases = tuple(mp2_bases)
        if len(bases) != 2 or not all(isinstance(item, CBSBasis) for item in bases):
            raise ValueError("mp2_bases must contain two CBSBasis records")
        low, high = bases
        if low.cardinal >= high.cardinal:
            raise ValueError("CBS bases must have strictly increasing cardinal numbers")
        if low.basis.identity == high.basis.identity:
            raise ValueError("CBS extrapolation requires two distinct bases")
        small = (
            low.basis if correction_basis is None else _basis_snapshot(correction_basis)
        )
        if (
            len(
                {
                    low.basis.representation,
                    high.basis.representation,
                    small.representation,
                }
            )
            != 1
        ):
            raise ValueError("all CBS bases must use the same AO representation")
        if device not in ("cpu", "cuda"):
            raise ValueError("CBS device must be 'cpu' or 'cuda'")
        auxiliaries = {}
        if auxiliary_bases is not None:
            fitted = tuple(_basis_snapshot(basis) for basis in auxiliary_bases)
            if len(fitted) != 2:
                raise ValueError("DF-CBS requires two explicit auxiliary bases")
            auxiliaries = {
                low.basis.identity: fitted[0],
                high.basis.identity: fitted[1],
            }
            if correction_auxiliary_basis is not None:
                correction_auxiliary = _basis_snapshot(correction_auxiliary_basis)
                if (
                    small.identity in auxiliaries
                    and auxiliaries[small.identity].identity
                    != correction_auxiliary.identity
                ):
                    raise ValueError(
                        "equal CBS orbital bases must share their auxiliary basis"
                    )
                auxiliaries[small.identity] = correction_auxiliary
            if small.identity not in auxiliaries:
                raise ValueError(
                    "a distinct DF correction basis requires correction_auxiliary_basis"
                )
        elif correction_auxiliary_basis is not None:
            raise ValueError("correction_auxiliary_basis requires auxiliary_bases")
        self._auxiliary_bases = MappingProxyType(auxiliaries)
        if preconvergence == "mixed" and (not auxiliaries or device != "cuda"):
            raise NotImplementedError("mixed CBS preconvergence requires CUDA DF bases")
        if hf_reference not in ("exact", "df"):
            raise ValueError("hf_reference must be 'exact' or 'df'")
        if hf_reference == "df" and not auxiliaries:
            raise ValueError("DF-HF CBS requires explicit auxiliary_bases")
        if device == "cpu" and hf_reference == "df":
            raise NotImplementedError(
                "CPU fitted CBS currently requires hf_reference='exact'"
            )
        self.hf_reference = hf_reference
        checked_integer(device_id, "CBS device ID", high=2**31 - 1)
        if hf_extrapolation not in ("exponential", "highest"):
            raise ValueError("hf_extrapolation must be 'exponential' or 'highest'")
        for name, value in (
            ("correlation_exponent", correlation_exponent),
            ("hf_exponent", hf_exponent),
        ):
            if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        options = dict(calculator_options or {})
        allowed = {
            "correlation_memory_budget_bytes",
            "mp2_denominator_threshold",
            "ccsd_max_iterations",
            "ccsd_diis_history",
            "ccsd_energy_tolerance",
            "ccsd_residual_tolerance",
            "ccsd_denominator_threshold",
            "ccsd_damping",
            "ccsd_level_shift",
            "max_iterations",
            "energy_tolerance",
            "density_tolerance",
            "diis_history",
            "screening_tolerance",
            "resource_budget",
            "initial_guess",
        }
        unknown = options.keys() - allowed
        if unknown:
            raise ValueError(
                f"unsupported CBS calculator options: {', '.join(sorted(unknown))}"
            )
        requested_options = options
        options = {
            "max_iterations": 200,
            "energy_tolerance": 1e-12,
            "density_tolerance": 1e-10,
            "ccsd_max_iterations": 150,
            "ccsd_energy_tolerance": 1e-12,
            "ccsd_residual_tolerance": 1e-10,
            **options,
        }
        self.mp2_bases = bases
        self.correction_basis = small
        self.device = device
        self.device_id = device_id
        self.correlation_exponent = float(correlation_exponent)
        self.hf_extrapolation = hf_extrapolation
        self.hf_exponent = float(hf_exponent)
        self._options = options
        self._lock = threading.Lock()
        policy_library = _native.load_library(device="cpu", device_id=0)
        self._plan = native_cbs_plan(
            policy_library,
            low.cardinal,
            high.cardinal,
            self.correlation_exponent,
            self.hf_exponent,
            hf_extrapolation,
        )
        self._compose = NativeCbsComposer(policy_library, self._plan)
        self.mp2_weights = self._plan.mp2_weights
        self.hf_weights = self._plan.hf_weights

        identities = (low.basis.identity, high.basis.identity, small.identity)
        correction_role, restricted_schedule = native_cbs_schedule(
            policy_library,
            self._plan,
            identities,
            unrestricted=False,
            fitted=bool(self._auxiliary_bases),
            fitted_reference=hf_reference == "df",
        )
        unrestricted_correction, unrestricted_schedule = native_cbs_schedule(
            policy_library,
            self._plan,
            identities,
            unrestricted=True,
            fitted=bool(self._auxiliary_bases),
            fitted_reference=hf_reference == "df",
        )
        if unrestricted_correction != correction_role:
            raise RuntimeError("native CBS schedules disagree on basis identity")
        self._schedules = (restricted_schedule, unrestricted_schedule)

        from ._correlation_convergence import cbs_convergence_policy

        convergence = cbs_convergence_policy(
            policy_library,
            self._plan,
            correction_role,
            policy.budget,
            default_standard=policy.profile == "standard",
        )
        budget, component_budget = (
            convergence.total_budget,
            convergence.component_budget,
        )
        scale, limits = convergence.scale, convergence.limits
        if scale:
            for name in (
                "energy_tolerance",
                "density_tolerance",
                "ccsd_energy_tolerance",
                "ccsd_residual_tolerance",
            ):
                options[name] = min(
                    requested_options.get(name, limits[name]), limits[name]
                )
            options["_correlation_convergence_budget"] = component_budget
        # A post-HF reference must satisfy its canonical-frame export contract.
        # Relaxing this density gate can terminate SCF before a valid reference
        # exists (notably stretched H2), even when the energy has stabilized.
        # Keep the same ceiling for both routine names and preserve tighter input.
        options["density_tolerance"] = min(options["density_tolerance"], 1e-11)
        # An energy-change plateau can coexist with observable error on a
        # poorly conditioned reference branch. Retain a physical residual cap
        # independently of the budget scale, while honoring tighter controls.
        options["ccsd_residual_tolerance"] = min(
            options["ccsd_residual_tolerance"], 1e-7
        )
        # Publish configured limits, not an invented observable error estimate.
        self._convergence = {
            "requested_policy": policy.profile,
            "preconvergence": preconvergence,
            "selected": "relaxed" if scale else "strict_fp64",
            "arithmetic_request": "df_ccsd_fp32_preconvergence"
            if scale and self._auxiliary_bases
            else "fp64",
            "reason": "budget_scaled_convergence"
            if scale
            else (
                "component_budget_requires_strict" if budget else "tight_convergence"
            ),
            "budget": asdict(budget) if budget is not None else None,
            "component_budget": asdict(component_budget)
            if component_budget is not None
            else None,
            "coefficient_l1": convergence.coefficient_l1,
            "scale": scale,
            "limits": {
                **limits,
                **{
                    name: min(options[name], limits[name])
                    for name in (
                        "energy_tolerance",
                        "density_tolerance",
                        "ccsd_energy_tolerance",
                        "ccsd_residual_tolerance",
                    )
                },
            },
        }

    def singlepoint(
        self,
        atoms: Iterable[Atom | tuple[str | int, Sequence[float]]],
        *,
        charge: int = 0,
        multiplicity: int = 1,
        properties: Iterable[str] = ("energy", "forces"),
    ) -> CBSResult:
        """Return a complete composite, or raise without publishing partial data.

        Coordinates are Bohr. Energy is always computed; explicit energy-only
        requests omit every analytic-force endpoint and all returned forces.
        HF and correction-basis MP2 companions are produced by the same native
        reference owner, without independent same-basis SCF endpoints.
        Multiplicities above one select UHF/UMP2/UCCSD(T), with energy and
        analytic forces on CPU/CUDA. Explicit auxiliary bases select fitted
        correlation; ``hf_reference="df"`` also fits the UHF reference.
        """
        with self._lock:
            started = time.perf_counter()
            geometry = tuple(Atom.from_value(atom) for atom in atoms)
            checked_integer(multiplicity, "multiplicity", low=1, high=2**31 - 1)
            unrestricted = multiplicity != 1
            if isinstance(properties, (str, bytes)):
                raise TypeError("properties must be an iterable of property names")
            requested = frozenset(properties)
            if "energy" not in requested or requested - {"energy", "forces"}:
                raise ValueError(
                    "CBS properties must include energy and optionally forces"
                )
            forces_requested = "forces" in requested
            options = self._options
            convergence = self._convergence
            if unrestricted:
                from ._correlation_convergence import convergence_limits

                # Unrestricted owners do not admit the relaxed-convergence
                # transport. Preserve their strict gates and tighter inputs.
                limits = convergence_limits(None)
                options = dict(options)
                options.pop("_correlation_convergence_budget", None)
                for name in (
                    "energy_tolerance",
                    "density_tolerance",
                    "ccsd_energy_tolerance",
                    "ccsd_residual_tolerance",
                ):
                    options[name] = min(options[name], limits[name])
                convergence = {
                    **convergence,
                    "selected": "strict_fp64",
                    "reason": "unrestricted_strict_convergence",
                    "scale": 0.0,
                    "limits": {
                        **limits,
                        **{name: options[name] for name in limits if name in options},
                    },
                }
            expected_backend = "cuda" if self.device == "cuda" else "cpu_reference"
            native_properties = (
                ("energy", "forces") if forces_requested else ("energy",)
            )
            low, high = self.mp2_bases
            hamiltonians = []
            for record in (low.basis, high.basis, self.correction_basis):
                electron_state(
                    geometry,
                    charge=charge,
                    multiplicity=multiplicity,
                    element_metadata=record.by_element,
                )
                record.shells_for(geometry)
                # Extrapolate basis error, never a change in the ionic operator.
                # Compare the typed residual terms handed to the native owner,
                # not JSON whitespace or decimal-number spellings.
                cores, residual_terms = resolve_ecp(record, geometry)
                hamiltonians.append(
                    (
                        tuple(
                            record.by_element[atom.atomic_number].nuclear_charge
                            for atom in geometry
                        ),
                        tuple(cores),
                        tuple(sorted(residual_terms)),
                    )
                )
            if any(identity != hamiltonians[0] for identity in hamiltonians[1:]):
                raise ValueError(
                    "all CBS orbital bases must use the same ECP Hamiltonian"
                )

            basis_slots = (low.basis, high.basis, self.correction_basis)
            schedule = self._schedules[int(unrestricted)]
            if self.device == "cpu" and self._auxiliary_bases:
                if not unrestricted:
                    raise NotImplementedError(
                        "CPU fitted CBS currently supports only unrestricted UHF/UMP2/UCCSD(T)"
                    )
                if options.get("resource_budget") is not None:
                    raise NotImplementedError(
                        "CPU fitted CBS native execution does not accept an external ResourceBudget"
                    )
                return _execute_native_cbs(
                    self,
                    geometry,
                    charge=charge,
                    multiplicity=multiplicity,
                    forces_requested=forces_requested,
                    options=options,
                    convergence=convergence,
                    schedule=schedule,
                    basis_slots=basis_slots,
                    started=started,
                )
            if _uses_native_conventional_cbs(self, options, schedule):
                return _execute_native_cbs(
                    self,
                    geometry,
                    charge=charge,
                    multiplicity=multiplicity,
                    forces_requested=forces_requested,
                    options=options,
                    convergence=convergence,
                    schedule=schedule,
                    basis_slots=basis_slots,
                    started=started,
                )
            completed_roles: dict[int, Result] = {}
            components = []
            execution_groups = []
            warmup_requested = False
            automatic_warmup = False
            warmup_fallback = None
            for group in schedule:
                basis = basis_slots[group.basis_slot]
                identity = basis.identity
                component_started = time.perf_counter()
                primary = group.components[0].method
                requested_methods = tuple(item.method for item in group.components)
                requested = set(requested_methods)
                companions = requested_methods[1:]
                calculator = Calculator(
                    method=primary,
                    basis=basis,
                    device=self.device,
                    device_id=self.device_id,
                    precision="fp64",
                    **(
                        {"_correlation_preconvergence": self.preconvergence}
                        if primary == "df-ccsd(t)" and self.policy.profile != "fp64"
                        else {}
                    ),
                    **(
                        {
                            "density_fitting": group.density_fitting,
                            "auxiliary_basis": self._auxiliary_bases[identity],
                        }
                        if group.density_fitting != "none"
                        else {}
                    ),
                    **options,
                )
                if primary == "df-ccsd(t)":
                    selected_warmup = getattr(
                        calculator, "_correlation_preconvergence", None
                    )
                    automatic_warmup = selected_warmup == "auto"
                    warmup_requested = selected_warmup == "mixed" or (
                        selected_warmup is None and convergence["scale"] > 0
                    )
                    warmup_fallback = getattr(
                        calculator, "_correlation_preconvergence_fallback", None
                    )
                try:
                    results = calculator.singlepoint_components(
                        geometry,
                        companions=companions,
                        charge=charge,
                        multiplicity=multiplicity,
                        properties=native_properties,
                    )
                    if set(results) != requested:
                        raise RuntimeError(
                            "CBS native group returned incomplete components"
                        )
                    for component in group.components:
                        result = results[component.method]
                        for role_index in component.roles:
                            role = _COMPONENT_ROLES[role_index]
                            if (
                                not result.converged
                                or result.executed_backend != expected_backend
                            ):
                                raise RuntimeError(
                                    f"CBS {role} did not complete on {self.device}"
                                )
                            if not math.isfinite(result.energy):
                                raise RuntimeError(
                                    f"CBS {role} returned a nonfinite energy"
                                )
                            if forces_requested and (
                                result.forces is None
                                or result.forces.shape != (len(geometry), 3)
                                or not np.all(np.isfinite(result.forces))
                            ):
                                raise RuntimeError(
                                    f"CBS {role} returned invalid analytic forces"
                                )
                finally:
                    calculator.clear_cache()
                elapsed = time.perf_counter() - component_started
                execution_groups.append(
                    {
                        "basis_identity": identity,
                        "primary": primary,
                        "methods": tuple(sorted(requested)),
                        "elapsed_seconds": elapsed,
                    }
                )
                for item in group.components:
                    result = results[item.method]
                    for role_index in item.roles:
                        completed_roles[role_index] = result
                    components.append(
                        CBSComponent(
                            tuple(_COMPONENT_ROLES[index] for index in item.roles),
                            item.method,
                            identity,
                            item.coefficient,
                            result,
                            elapsed,
                        )
                    )

            if set(completed_roles) != set(range(len(_COMPONENT_ROLES))):
                raise RuntimeError("CBS native schedule omitted an observable role")
            ordered = tuple(completed_roles[role] for role in range(6))
            components = tuple(components)
            energies, force_blocks = self._compose(
                tuple(result.energy for result in ordered),
                tuple(result.forces for result in ordered)
                if forces_requested
                else None,
            )
            energy, hf_energy, mp2_energy, delta_energy = energies
            hf_forces = mp2_forces = delta_forces = forces = None
            if force_blocks is not None:
                forces, hf_forces, mp2_forces, delta_forces = force_blocks
            # Report actual arithmetic from the copied native counters. A
            # resource-refused FP32 request must not be relabelled as mixed.
            arithmetic = "fp64"
            lambda_request = "fp64" if forces is not None else "not_requested"
            lambda_arithmetic = lambda_request
            if automatic_warmup:
                # Native dimensions/resource ownership decide admission. Do
                # not infer a mixed request merely from Python's auto setting.
                performance = next(
                    component.result.cc_performance
                    for component in components
                    if component.method == "df-ccsd(t)"
                )
                if performance is None or performance.ccsd_fp32_requested is None:
                    raise RuntimeError("CBS lacks native FP32 admission telemetry")
                warmup_requested = performance.ccsd_fp32_requested
            if warmup_requested:
                performance = next(
                    component.result.cc_performance
                    for component in components
                    if component.method == "df-ccsd(t)"
                )
                if performance is None or performance.ccsd_fp32_requested is not True:
                    raise RuntimeError("CBS lacks native FP32 admission telemetry")
                if performance.ccsd_fp32_executed and performance.ccsd_fp32_gemm_calls:
                    arithmetic = "mixed"
                if forces is not None:
                    lambda_request = "df_lambda_fp32_preconvergence"
                    if performance.lambda_fp32_requested is not True:
                        raise RuntimeError(
                            "CBS lacks native Lambda FP32 admission telemetry"
                        )
                    if (
                        performance.lambda_fp32_executed
                        and performance.lambda_fp32_gemm_calls
                    ):
                        lambda_arithmetic = arithmetic = "mixed"
            return CBSResult(
                energy,
                forces,
                hf_energy,
                mp2_energy,
                delta_energy,
                hf_forces,
                mp2_forces,
                delta_forces,
                self.hf_weights,
                self.mp2_weights,
                components,
                True,
                expected_backend,
                {
                    "mp2": [
                        {
                            "identity": item.basis.identity,
                            "name": item.basis.name,
                            "cardinal": item.cardinal,
                        }
                        for item in self.mp2_bases
                    ],
                    "correction": {
                        "identity": self.correction_basis.identity,
                        "name": self.correction_basis.name,
                    },
                    "representation": low.basis.representation,
                    "hf_extrapolation": self.hf_extrapolation,
                    "hf_exponent": self.hf_exponent,
                    "correlation_exponent": self.correlation_exponent,
                    "frozen_core": 0,
                    "ecp_core_electrons": tuple(
                        low.basis.by_element[atom.atomic_number].ecp_core_electrons
                        for atom in geometry
                    ),
                    "density_fitting": bool(self._auxiliary_bases),
                    "hf_reference": self.hf_reference,
                    "spin_reference": "uhf" if unrestricted else "rhf",
                    "charge": charge,
                    "multiplicity": multiplicity,
                    "auxiliary_basis_identities": {
                        identity: basis.identity
                        for identity, basis in self._auxiliary_bases.items()
                    },
                },
                time.perf_counter() - started,
                tuple(execution_groups),
                {
                    **convergence,
                    "selected": "strict"
                    if warmup_requested and not convergence["scale"]
                    else convergence["selected"],
                    "arithmetic_request": "df_ccsd_fp32_preconvergence"
                    if warmup_requested
                    else "fp64",
                    "preconvergence_fallback": warmup_fallback,
                    "preconvergence_selection": "mixed" if warmup_requested else "fp64",
                    "arithmetic": arithmetic,
                    "lambda_arithmetic_request": lambda_request,
                    "lambda_arithmetic": lambda_arithmetic,
                    "limits": dict(convergence["limits"]),
                    "budget": dict(convergence["budget"])
                    if convergence["budget"]
                    else None,
                    "component_budget": dict(convergence["component_budget"])
                    if convergence["component_budget"]
                    else None,
                },
            )


__all__ = ["CBSBasis", "CBSComponent", "CBSResult", "CCSDTCBSCalculator"]
