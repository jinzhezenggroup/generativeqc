"""Typed, bounded orchestration for deterministic low-cost-to-target HF solves.

The source stage is only an initialization proposal.  It never substitutes for
the requested target model, its convergence, or its observable-accuracy audit.
"""

from __future__ import annotations

import math
import time
import typing
from contextlib import ExitStack, suppress
from copy import deepcopy
from dataclasses import InitVar, asdict, dataclass
from enum import Enum
from hashlib import sha256

import numpy as np

from . import _native
from ._progressive_native import (
    HFEvent,
    HFOperationResult,
    can_execute_natively,
    execute_adaptive_progressive_hf,
    execute_progressive_hf,
    has_any_protocol,
    run_hf_schedule,
)
from .accuracy import AccuracyAssessment, ErrorEvidence, ResolvedModel, TargetAccuracy
from .calculator import Atom
from .fock import FockBuildSpec, FockPlan
from .overlap import cross_overlap
from .profiles import canonical_hash
from .progressive import _retained_density, initialize_from
from .projection import ProjectionPolicy, ProjectionRejected

if typing.TYPE_CHECKING:
    from .batch import BatchItemResult

_SCHEMA_VERSION = 1


def _positive(value: typing.Any, name: str) -> float:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a finite positive number")
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise ValueError(f"{name} must be a finite positive number")
    return result


def _identity(value: typing.Any, name: str, *, digest: bool = False) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty identity")
    if digest and (len(value) != 64 or any(c not in "0123456789abcdef" for c in value)):
        raise ValueError(f"{name} must be a lowercase SHA-256 identity")
    return value


def _provider_hashes(
    metadata: typing.Mapping[str, typing.Any],
) -> tuple[tuple[str, str], ...]:
    """Detach mathematical and source identities for every final basis provider."""
    values: list[tuple[str, str]] = []
    for role in ("orbital", "auxiliary"):
        record = metadata.get(role)
        if record is None:
            continue
        for name in ("mathematical_identity", "basis_identity"):
            values.append(
                (f"{role}.{name}", _identity(record[name], name, digest=True))
            )
        provenance = record.get("provenance", {})
        values.append(
            (
                f"{role}.source_checksum",
                _identity(
                    provenance.get("checksum"), "basis source checksum", digest=True
                ),
            )
        )
    if not values:
        raise ValueError("target provider metadata has no orbital basis identity")
    return tuple(values)


@dataclass(frozen=True)
class HFConvergence:
    """One stage's solver tolerances, with a target-only physical residual gate."""

    energy_change: float
    density_rms: float
    maximum_iterations: int
    physical_residual_rms: float | None = None

    def __post_init__(self) -> None:
        """Validate positive convergence tolerances and the iteration limit."""
        object.__setattr__(
            self, "energy_change", _positive(self.energy_change, "energy tolerance")
        )
        object.__setattr__(
            self, "density_rms", _positive(self.density_rms, "density tolerance")
        )
        if type(self.maximum_iterations) is not int or self.maximum_iterations < 1:
            raise ValueError("maximum_iterations must be a positive integer")
        if self.physical_residual_rms is not None:
            object.__setattr__(
                self,
                "physical_residual_rms",
                _positive(self.physical_residual_rms, "physical residual tolerance"),
            )


@dataclass(frozen=True)
class ArithmeticPolicy:
    """Requested arithmetic and the strict final-state contract from #174."""

    requested_precision: str
    required_final_bits: int = 64
    require_strict_refinement: bool = False

    def __post_init__(self) -> None:
        """Require final FP64 arithmetic and strict refinement for automatic precision."""
        if self.requested_precision not in ("fp64", "auto"):
            raise ValueError("HF arithmetic must request fp64 or auto")
        if type(self.required_final_bits) is not int or self.required_final_bits != 64:
            raise ValueError("the first HF controller requires a final FP64 state")
        if type(self.require_strict_refinement) is not bool:
            raise TypeError("require_strict_refinement must be boolean")
        if self.requested_precision == "auto" and not self.require_strict_refinement:
            raise ValueError("auto arithmetic must require strict target refinement")
        if self.requested_precision == "fp64" and self.require_strict_refinement:
            raise ValueError("an all-FP64 stage does not have a mixed-state refinement")

    @property
    def is_strict_target(self) -> bool:
        """Report whether the arithmetic policy establishes a final FP64 target state."""
        return self.required_final_bits == 64 and (
            self.requested_precision == "fp64" or self.require_strict_refinement
        )


class StageRole(str, Enum):
    "Role of a stage in the deterministic progressive HF plan."

    INITIALIZATION = "initialization"
    TARGET = "target"


class TransferOperation(str, Enum):
    "Supported density-transfer operation between progressive HF stages."

    METRIC_PROJECTED_DENSITY = "metric_projected_density"
    NONE = "none"


@dataclass(frozen=True)
class TargetProblem:
    """Immutable requested HF physics, provider, observables and final gates.

    Grid and local-policy identities are explicit even though this first HF slice
    requires both to be absent.  Future adapters therefore cannot silently add
    or redefine either part of the target.
    """

    model: ResolvedModel
    provider_identity: str
    provider_hashes: tuple[tuple[str, str], ...]
    accuracy: TargetAccuracy
    convergence: HFConvergence
    atom_count: int
    grid_policy_identity: str | None = None
    local_policy_identity: str | None = None
    schema_version: int = _SCHEMA_VERSION

    def __post_init__(self) -> None:
        """Validate the RHF/UHF target, physical residual gate, and provider hashes."""
        if not isinstance(self.model, ResolvedModel) or self.model.method not in (
            "rhf",
            "uhf",
        ):
            raise TypeError(
                "the first progressive target must be a resolved RHF/UHF model"
            )
        if not isinstance(self.accuracy, TargetAccuracy):
            raise TypeError("target accuracy must use the #173 typed contract")
        if not isinstance(self.convergence, HFConvergence):
            raise TypeError("target convergence must be typed")
        if self.convergence.physical_residual_rms is None:
            raise ValueError("target convergence requires a physical residual gate")
        if type(self.atom_count) is not int or self.atom_count < 1:
            raise ValueError("target atom_count must be a positive integer")
        _identity(self.provider_identity, "target provider identity", digest=True)
        hashes = tuple(tuple(pair) for pair in self.provider_hashes)
        if not hashes or any(len(pair) != 2 for pair in hashes):
            raise ValueError("target provider hashes require named hash pairs")
        for name, value in hashes:
            _identity(name, "provider hash name")
            _identity(value, "provider hash", digest=True)
        if len({name for name, _ in hashes}) != len(hashes):
            raise ValueError("duplicate target provider hash names")
        object.__setattr__(self, "provider_hashes", tuple(sorted(hashes)))
        if (
            self.grid_policy_identity is not None
            or self.local_policy_identity is not None
        ):
            raise ValueError(
                "grid and local-policy adapters are outside the first HF slice"
            )
        if (
            type(self.schema_version) is not int
            or self.schema_version != _SCHEMA_VERSION
        ):
            raise ValueError("unsupported TargetProblem schema")

    @property
    def identity(self) -> str:
        """Return the canonical hash of the complete serialized target problem."""
        return canonical_hash(self.to_dict())

    def to_dict(self) -> dict:
        """Serialize model, provider, accuracy, convergence, and policy identities."""
        return {
            "schema_version": self.schema_version,
            "model": self.model.to_dict(),
            "provider_identity": self.provider_identity,
            "provider_hashes": self.provider_hashes,
            "accuracy": self.accuracy.to_dict(),
            "convergence": asdict(self.convergence),
            "atom_count": self.atom_count,
            "grid_policy_identity": self.grid_policy_identity,
            "local_policy_identity": self.local_policy_identity,
        }

    @classmethod
    def from_calculator(
        cls,
        calculator: typing.Any,
        atoms: typing.Iterable[typing.Any],
        *,
        charge: int = 0,
        multiplicity: int = 1,
        accuracy: TargetAccuracy | None = None,
        physical_residual_tolerance: float | None = None,
    ) -> TargetProblem:
        """Snapshot an HF calculator without performing integral or SCF work."""
        atoms = tuple(Atom.from_value(atom) for atom in atoms)
        selected_accuracy = (
            calculator._target_accuracy if accuracy is None else accuracy
        )
        if not isinstance(selected_accuracy, TargetAccuracy):
            raise TypeError("TargetProblem requires an explicit TargetAccuracy request")
        metadata = calculator.basis_metadata(
            atoms, charge=charge, multiplicity=multiplicity
        )
        residual = (
            min(1.0e-8, calculator._density_tolerance)
            if physical_residual_tolerance is None
            else physical_residual_tolerance
        )
        return cls(
            model=calculator.resolved_model(
                atoms, charge=charge, multiplicity=multiplicity
            ),
            provider_identity=metadata["model_identity"],
            provider_hashes=_provider_hashes(metadata),
            accuracy=selected_accuracy,
            convergence=HFConvergence(
                calculator._energy_tolerance,
                calculator._density_tolerance,
                calculator._max_iterations,
                residual,
            ),
            atom_count=len(atoms),
        )


@dataclass(frozen=True)
class StagePlan:
    """One resolved model, numerical policy, transfer edge and typed estimates."""

    stage_id: str
    role: StageRole
    model: ResolvedModel
    provider_identity: str
    provider_hashes: tuple[tuple[str, str], ...]
    arithmetic: ArithmeticPolicy
    convergence: HFConvergence
    transfer: TransferOperation
    estimated_cost_units: float | None = None
    error_evidence: tuple[ErrorEvidence, ...] = ()
    allowed_next_stages: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Validate stage roles, transfer, providers, convergence, evidence, and successors."""
        _identity(self.stage_id, "stage id")
        object.__setattr__(self, "role", StageRole(self.role))
        object.__setattr__(self, "transfer", TransferOperation(self.transfer))
        if not isinstance(self.model, ResolvedModel) or self.model.method not in (
            "rhf",
            "uhf",
        ):
            raise TypeError("HF StagePlan requires a resolved RHF/UHF model")
        _identity(self.provider_identity, "stage provider identity", digest=True)
        hashes = tuple(tuple(pair) for pair in self.provider_hashes)
        if not hashes or any(len(pair) != 2 for pair in hashes):
            raise ValueError("stage provider hashes require named hash pairs")
        for name, value in hashes:
            _identity(name, "provider hash name")
            _identity(value, "provider hash", digest=True)
        if len({name for name, _ in hashes}) != len(hashes):
            raise ValueError("duplicate stage provider hash names")
        object.__setattr__(self, "provider_hashes", tuple(sorted(hashes)))
        if not isinstance(self.arithmetic, ArithmeticPolicy) or not isinstance(
            self.convergence, HFConvergence
        ):
            raise TypeError("StagePlan requires typed arithmetic and convergence")
        if self.estimated_cost_units is not None:
            object.__setattr__(
                self,
                "estimated_cost_units",
                _positive(self.estimated_cost_units, "estimated stage cost"),
            )
        evidence = tuple(self.error_evidence)
        if any(not isinstance(item, ErrorEvidence) for item in evidence):
            raise TypeError("stage error estimates must use #173 ErrorEvidence")
        object.__setattr__(self, "error_evidence", evidence)
        next_stages = tuple(self.allowed_next_stages)
        for name in next_stages:
            _identity(name, "allowed next stage")
        if len(set(next_stages)) != len(next_stages):
            raise ValueError("duplicate allowed next stages")
        object.__setattr__(self, "allowed_next_stages", next_stages)


@dataclass(frozen=True)
class ProgressiveBudget:
    """Hard planning and execution bounds; failed source work remains charged."""

    maximum_stages: int = 2
    maximum_source_iterations: int = 100
    maximum_total_iterations: int = 200
    maximum_host_bytes: int = 256 << 20
    maximum_verification_host_bytes: int = 256 << 20
    maximum_total_fock_builds: int | None = None
    maximum_estimated_cost_units: float | None = None

    def __post_init__(self) -> None:
        """Require positive stage, iteration, storage, and optional work/cost limits."""
        for name in (
            "maximum_stages",
            "maximum_source_iterations",
            "maximum_total_iterations",
            "maximum_host_bytes",
            "maximum_verification_host_bytes",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.maximum_total_fock_builds is not None and (
            type(self.maximum_total_fock_builds) is not int
            or self.maximum_total_fock_builds < 1
        ):
            raise ValueError("maximum_total_fock_builds must be a positive integer")
        if self.maximum_estimated_cost_units is not None:
            object.__setattr__(
                self,
                "maximum_estimated_cost_units",
                _positive(
                    self.maximum_estimated_cost_units,
                    "maximum estimated cost",
                ),
            )


@dataclass(frozen=True)
class DeterministicHFPlan:
    """Exactly one optional initialization stage followed by the exact target."""

    problem: TargetProblem
    stages: tuple[StagePlan, ...]
    budget: ProgressiveBudget = ProgressiveBudget()
    # Execution binds admission to its already-selected library. This transport
    # input is not retained, serialized, compared or included in plan identity.
    _library: InitVar[typing.Any] = None

    def __post_init__(self, _library: typing.Any) -> None:
        """Validate the two-stage source-to-target plan against target identity and budget."""
        if not isinstance(self.problem, TargetProblem) or not isinstance(
            self.budget, ProgressiveBudget
        ):
            raise TypeError("plan requires typed target and budget")
        stages = tuple(self.stages)
        object.__setattr__(self, "stages", stages)
        if len(stages) != 2 or len(stages) > self.budget.maximum_stages:
            raise ValueError(
                "the first HF plan requires exactly source and target stages"
            )
        source, target = stages
        if (
            source.role is not StageRole.INITIALIZATION
            or target.role is not StageRole.TARGET
        ):
            raise ValueError("HF stages must be ordered initialization then target")
        if source.transfer is not TransferOperation.METRIC_PROJECTED_DENSITY:
            raise ValueError("the source stage must use #189 metric density projection")
        if target.transfer is not TransferOperation.NONE:
            raise ValueError("the final target stage cannot transfer onward")
        if (
            source.allowed_next_stages != (target.stage_id,)
            or target.allowed_next_stages
        ):
            raise ValueError(
                "the deterministic plan must have one source-to-target edge"
            )
        if source.stage_id == target.stage_id:
            raise ValueError("stage ids must be unique")
        for name in (
            "method",
            "geometry_hash",
            "electron_count",
            "multiplicity",
            "charge",
            "hamiltonian",
        ):
            if getattr(source.model, name) != getattr(self.problem.model, name):
                raise ValueError(f"source stage changed target-compatible {name}")
        if (
            target.model != self.problem.model
            or target.provider_identity != self.problem.provider_identity
            or target.provider_hashes != self.problem.provider_hashes
        ):
            raise ValueError(
                "final stage must preserve the exact TargetProblem identity"
            )
        if target.convergence != self.problem.convergence:
            raise ValueError("final stage changed target convergence requirements")
        if not target.arithmetic.is_strict_target:
            raise ValueError("final stage must establish a strict FP64 target state")
        from ._hf_plan_native import failures

        unmet = failures(source, target, self.budget, library=_library)
        if unmet & 1:
            raise ValueError(
                "the initialization solve cannot be stricter than the target"
            )
        if unmet & 2:
            raise ValueError("source iteration limit exceeds the progressive budget")
        if unmet & 4:
            raise ValueError("planned iterations exceed the progressive budget")
        for stage in stages:
            for evidence in stage.error_evidence:
                if evidence.model_id != self.problem.model.identity:
                    raise ValueError(
                        "stage error evidence changed the requested target"
                    )
                if evidence.evaluated_model_id != stage.model.identity:
                    raise ValueError(
                        "stage error evidence names a different evaluated model"
                    )
        if unmet & 8:
            raise ValueError("a cost-limited plan requires every stage cost estimate")
        if unmet & 16:
            raise ValueError("estimated stage cost exceeds the progressive budget")

    @property
    def identity(self) -> str:
        """Hash the target, ordered stages, evidence, and budget into a plan identity."""
        return canonical_hash(
            {
                "problem": self.problem.to_dict(),
                "stages": [
                    {
                        **asdict(stage),
                        "role": stage.role.value,
                        "transfer": stage.transfer.value,
                        "error_evidence": [
                            item.to_dict() for item in stage.error_evidence
                        ],
                    }
                    for stage in self.stages
                ],
                "budget": asdict(self.budget),
            }
        )


def _convergence(
    calculator: typing.Any, physical: float | None = None
) -> HFConvergence:
    return HFConvergence(
        calculator._energy_tolerance,
        calculator._density_tolerance,
        calculator._max_iterations,
        physical,
    )


def _arithmetic(calculator: typing.Any) -> ArithmeticPolicy:
    requested = {
        _native.PRECISION_FP64: "fp64",
        _native.PRECISION_AUTO: "auto",
    }.get(calculator._precision_mode)
    if requested is None:
        raise ValueError("unsupported progressive HF precision policy")
    return ArithmeticPolicy(
        requested,
        require_strict_refinement=requested == "auto",
    )


def make_deterministic_hf_plan(
    problem: TargetProblem,
    source_calculator: typing.Any,
    target_calculator: typing.Any,
    atoms: typing.Iterable[typing.Any],
    *,
    charge: int = 0,
    multiplicity: int = 1,
    budget: ProgressiveBudget | None = None,
    source_estimated_cost_units: float | None = None,
    target_estimated_cost_units: float | None = None,
    source_error_evidence: tuple[ErrorEvidence, ...] = (),
    target_error_evidence: tuple[ErrorEvidence, ...] = (),
) -> DeterministicHFPlan:
    """Resolve the fixed two-stage baseline against the current calculators."""
    if not isinstance(problem, TargetProblem):
        raise TypeError("problem must be a TargetProblem")
    atoms = tuple(Atom.from_value(atom) for atom in atoms)
    if target_calculator._target_accuracy != problem.accuracy:
        raise ValueError(
            "target calculator does not carry the TargetProblem accuracy request"
        )
    current_target = TargetProblem.from_calculator(
        target_calculator,
        atoms,
        charge=charge,
        multiplicity=multiplicity,
        accuracy=problem.accuracy,
        physical_residual_tolerance=problem.convergence.physical_residual_rms,
    )
    if current_target != problem:
        raise ValueError(
            "target calculator no longer matches the TargetProblem snapshot"
        )
    source_metadata = source_calculator.basis_metadata(
        atoms, charge=charge, multiplicity=multiplicity
    )
    source = StagePlan(
        "initial-hf",
        StageRole.INITIALIZATION,
        source_calculator.resolved_model(
            atoms, charge=charge, multiplicity=multiplicity
        ),
        source_metadata["model_identity"],
        _provider_hashes(source_metadata),
        _arithmetic(source_calculator),
        _convergence(source_calculator),
        TransferOperation.METRIC_PROJECTED_DENSITY,
        source_estimated_cost_units,
        source_error_evidence,
        ("target-hf",),
    )
    target = StagePlan(
        "target-hf",
        StageRole.TARGET,
        problem.model,
        problem.provider_identity,
        problem.provider_hashes,
        _arithmetic(target_calculator),
        problem.convergence,
        TransferOperation.NONE,
        target_estimated_cost_units,
        target_error_evidence,
    )
    return DeterministicHFPlan(
        problem,
        (source, target),
        ProgressiveBudget() if budget is None else budget,
        _library=target_calculator._library,
    )


@dataclass(frozen=True)
class StageExecution:
    "Execution status, performance, and physical diagnostics for one HF stage."

    stage_id: str
    role: StageRole
    status: str
    model_identity: str
    provider_identity: str
    iterations: int
    fock_builds: int | None
    seconds: float
    physical_residual_rms: float | None
    transfer_status: str
    restart_origin: str
    status_message: str


@dataclass(frozen=True)
class HFPhysicalResidualAudit:
    """Independent fixed-density target Fock/overlap residual and provenance."""

    model_identity: str
    provider_identity: str
    operator_identity: str
    execution_identity: str
    density_sha256: str
    overlap_sha256: str
    maximum_commutator: float
    rms_commutator: float
    fixed_density_energy: float
    energy_difference: float
    seconds: float

    def __post_init__(self) -> None:
        """Validate source hashes, finite energy, and nonnegative residual/timing values."""
        for name in (
            "model_identity",
            "provider_identity",
            "operator_identity",
            "execution_identity",
            "density_sha256",
            "overlap_sha256",
        ):
            _identity(getattr(self, name), name, digest=True)
        for name in (
            "maximum_commutator",
            "rms_commutator",
            "energy_difference",
            "seconds",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
            object.__setattr__(self, name, value)
        if not math.isfinite(self.fixed_density_energy):
            raise ValueError("fixed-density audit energy must be finite")


@dataclass(frozen=True)
class FinalVerification:
    """Exact-target, state, arithmetic, budget and accuracy-audit disposition."""

    status: str
    target_established: bool
    problem_identity: str
    requested_model_identity: str
    actual_model_identity: str
    requested_provider_identity: str
    actual_provider_identity: str
    requested_provider_hashes: tuple[tuple[str, str], ...]
    actual_provider_hashes: tuple[tuple[str, str], ...]
    physical_residual_rms: float | None
    physical_residual_max: float | None
    physical_residual_tolerance: float
    physical_residual_source: str
    physical_audit_identity: str | None
    fixed_density_energy_difference: float | None
    accuracy_status: str
    capabilities: tuple[str, ...]
    total_iterations: int
    total_fock_builds: int | None
    strict_cleanup: str
    reasons: tuple[str, ...]

    @property
    def succeeded(self) -> bool:
        """Report whether the final verification status is verified."""
        return self.status == "verified"


def finalize_hf_verification(
    problem: TargetProblem,
    target_stage: StagePlan,
    result: typing.Any,
    actual_model: ResolvedModel,
    actual_provider_hashes: tuple[tuple[str, str], ...],
    budget: ProgressiveBudget,
    executions: tuple[StageExecution, ...],
    *,
    accuracy: AccuracyAssessment | None = None,
    physical_audit: HFPhysicalResidualAudit | None = None,
    physical_audit_error: str | None = None,
    physical_audit_budget_exhausted: bool = False,
) -> FinalVerification:
    """Derive final acceptance through the shared native metadata policy.

    The first configured library supplies the current protocol for standalone
    calls. Missing support and native refusal are errors. Integer metadata
    outside the ABI retains explicit Python behavior without truncation.
    This does not perform a physical Fock audit.
    """
    return _finalize_hf_verification(
        problem,
        target_stage,
        result,
        actual_model,
        actual_provider_hashes,
        budget,
        executions,
        accuracy=accuracy,
        physical_audit=physical_audit,
        physical_audit_error=physical_audit_error,
        physical_audit_budget_exhausted=physical_audit_budget_exhausted,
    )


def _finalize_hf_verification(
    *args: typing.Any, library: typing.Any = None, **kwargs: typing.Any
) -> FinalVerification:
    """Bind running-controller decisions to its already selected native library."""
    from ._hf_verification_native import finalize

    native = finalize(*args, library=library, **kwargs)
    if native is not None:
        return native
    return _finalize_hf_verification_python(*args, **kwargs)


def _finalize_hf_verification_python(
    problem: TargetProblem,
    target_stage: StagePlan,
    result: typing.Any,
    actual_model: ResolvedModel,
    actual_provider_hashes: tuple[tuple[str, str], ...],
    budget: ProgressiveBudget,
    executions: tuple[StageExecution, ...],
    *,
    accuracy: AccuracyAssessment | None = None,
    physical_audit: HFPhysicalResidualAudit | None = None,
    physical_audit_error: str | None = None,
    physical_audit_budget_exhausted: bool = False,
) -> FinalVerification:
    """Verify unrepresentable integer metadata without truncation; never a native retry."""
    if (
        not isinstance(problem, TargetProblem)
        or target_stage.role is not StageRole.TARGET
    ):
        raise TypeError("final verification requires the typed target stage")
    actual_provider_identity = result.basis_metadata.get("model_identity", "")
    target_reasons: list[str] = []
    budget_reasons: list[str] = []
    if physical_audit_budget_exhausted:
        budget_reasons.append("physical verification host budget was exhausted")
    if actual_model.identity != problem.model.identity:
        target_reasons.append("executed scientific model differs from TargetProblem")
    if actual_provider_identity != problem.provider_identity:
        target_reasons.append("executed provider identity differs from TargetProblem")
    actual_hashes = tuple(sorted(tuple(pair) for pair in actual_provider_hashes))
    if actual_hashes != problem.provider_hashes:
        target_reasons.append("executed provider hashes differ from TargetProblem")
    if not bool(getattr(result, "succeeded", False)) or not bool(result.converged):
        target_reasons.append("target HF did not converge successfully")
    if not math.isfinite(float(result.energy)):
        target_reasons.append("target energy is nonfinite")
    if not math.isfinite(float(result.energy_change)) or abs(result.energy_change) > (
        problem.convergence.energy_change
    ):
        target_reasons.append("target energy-change tolerance is unmet")
    if not math.isfinite(float(result.density_rms)) or result.density_rms > (
        problem.convergence.density_rms
    ):
        target_reasons.append("target density tolerance is unmet")
    residual = result.physical_residual_rms
    residual_max = None
    residual_source = "native_result" if residual is not None else "unavailable"
    audit_identity = None
    energy_difference = None
    if physical_audit is not None:
        if not isinstance(physical_audit, HFPhysicalResidualAudit):
            raise TypeError("physical audit must be an HFPhysicalResidualAudit")
        if (
            physical_audit.model_identity != problem.model.identity
            or physical_audit.provider_identity != problem.provider_identity
        ):
            target_reasons.append(
                "physical residual audit changed the requested target"
            )
        residual = physical_audit.rms_commutator
        residual_max = physical_audit.maximum_commutator
        residual_source = "fixed_density_target_audit"
        audit_identity = physical_audit.operator_identity
        energy_difference = physical_audit.energy_difference
        if energy_difference > max(1.0e-10, problem.convergence.energy_change):
            target_reasons.append(
                "fixed-density audit energy differs from target result"
            )
    elif physical_audit_error is not None:
        target_reasons.append(
            f"target physical residual audit failed: {physical_audit_error}"
        )
    if residual is None or not math.isfinite(float(residual)):
        target_reasons.append("target physical residual is unavailable")
    elif (residual_max if residual_max is not None else residual) > typing.cast(
        "float", problem.convergence.physical_residual_rms
    ):
        target_reasons.append("target physical residual tolerance is unmet")
    requested_observables = {item.observable for item in problem.accuracy.observables}
    capabilities = {"energy"}
    if result.forces is not None:
        forces = np.asarray(result.forces)
        real_numeric = np.issubdtype(forces.dtype, np.number) and not np.issubdtype(
            forces.dtype, np.complexfloating
        )
        if (
            forces.shape == (problem.atom_count, 3)
            and real_numeric
            and np.isfinite(forces).all()
        ):
            capabilities.add("forces")
    missing = requested_observables - capabilities
    if missing:
        target_reasons.append(
            "target result omitted required observables: " + ", ".join(sorted(missing))
        )
    precision = result.precision
    strict_cleanup = "unavailable"
    if not isinstance(precision, dict) or precision.get("requested_mode") != (
        target_stage.arithmetic.requested_precision
    ):
        target_reasons.append("executed arithmetic policy differs from StagePlan")
    elif precision.get("effective_bits") != 64:
        target_reasons.append("strict final arithmetic was not established")
    elif target_stage.arithmetic.requested_precision == "auto":
        if not precision.get("strict_refinement_applied"):
            target_reasons.append("auto arithmetic omitted strict target cleanup")
            strict_cleanup = "missing"
        else:
            strict_cleanup = "applied"
    else:
        strict_cleanup = "not_required_fp64"
    total_iterations = sum(item.iterations for item in executions)
    if total_iterations > budget.maximum_total_iterations:
        budget_reasons.append("actual iterations exceeded the progressive budget")
    fock_values = tuple(item.fock_builds for item in executions)
    total_fock_builds = (
        sum(typing.cast("int", value) for value in fock_values)
        if all(value is not None for value in fock_values)
        else None
    )
    if budget.maximum_total_fock_builds is not None:
        if total_fock_builds is None:
            budget_reasons.append("Fock-build budget could not be verified")
        elif total_fock_builds > budget.maximum_total_fock_builds:
            budget_reasons.append("actual Fock builds exceeded the progressive budget")
    selected_accuracy = result.accuracy if accuracy is None else accuracy
    accuracy_status = "unverified"
    if selected_accuracy is not None:
        if not isinstance(selected_accuracy, AccuracyAssessment):
            raise TypeError("final accuracy must be an AccuracyAssessment")
        if (
            selected_accuracy.model != problem.model
            or selected_accuracy.target != problem.accuracy
        ):
            target_reasons.append("accuracy assessment changed the requested target")
        else:
            accuracy_status = selected_accuracy.status
    if budget_reasons:
        status = "budget_exhausted"
    elif target_reasons or accuracy_status in (
        "unconverged",
        "observed_unmet",
        "estimated_above_target",
    ):
        status = "unmet"
    elif accuracy_status == "observed_met":
        status = "verified"
    else:
        status = "unverified"
    reasons = target_reasons + budget_reasons
    if status == "unverified":
        reasons.append(f"observable accuracy status is {accuracy_status}")
    return FinalVerification(
        status=status,
        target_established=not target_reasons,
        problem_identity=problem.identity,
        requested_model_identity=problem.model.identity,
        actual_model_identity=actual_model.identity,
        requested_provider_identity=problem.provider_identity,
        actual_provider_identity=actual_provider_identity,
        requested_provider_hashes=problem.provider_hashes,
        actual_provider_hashes=actual_hashes,
        physical_residual_rms=residual,
        physical_residual_max=residual_max,
        physical_residual_tolerance=typing.cast(
            "float", problem.convergence.physical_residual_rms
        ),
        physical_residual_source=residual_source,
        physical_audit_identity=audit_identity,
        fixed_density_energy_difference=energy_difference,
        accuracy_status=accuracy_status,
        capabilities=tuple(sorted(capabilities)),
        total_iterations=total_iterations,
        total_fock_builds=total_fock_builds,
        strict_cleanup=strict_cleanup,
        reasons=tuple(reasons),
    )


@dataclass(frozen=True)
class ProgressiveHFResult:
    "Source and target HF results with strict final verification evidence."

    target: BatchItemResult
    source: BatchItemResult
    plan: DeterministicHFPlan
    executions: tuple[StageExecution, ...]
    verification: FinalVerification
    diagnostics: dict
    target_density: np.ndarray | None

    @property
    def succeeded(self) -> bool:
        """Report whether the result passed final target verification."""
        return self.verification.succeeded


def _audit_target_physical_residual(
    problem: TargetProblem,
    calculator: typing.Any,
    atoms: tuple[Atom, ...],
    density: np.ndarray,
    target_energy: float,
    *,
    charge: int,
    multiplicity: int,
    maximum_host_bytes: int,
) -> HFPhysicalResidualAudit:
    """Rebuild the exact target Fock once and audit FDS-SDF at its final density."""
    from ._hf_physical_native import audit, owns_admission

    started = time.perf_counter()
    if type(maximum_host_bytes) is not int or maximum_host_bytes < 1:
        raise ValueError("maximum verification host bytes must be positive")

    def compatibility_admission() -> None:
        """Preserve the full provider and publication budget outside native scope."""
        from generativeqc_compiler.common.resources import ResourceBudget

        orbital_count = density.shape[-1]
        spin_channels = 2 if problem.model.method == "uhf" else 1
        workspace_bytes = 8 * orbital_count**2 * (12 * spin_channels + 8)
        if workspace_bytes > maximum_host_bytes:
            raise MemoryError("physical verification workspace exceeds host budget")
        calculator.estimate_resources(
            [atoms],
            charges=[charge],
            multiplicities=[multiplicity],
            budget=ResourceBudget(
                host_bytes=maximum_host_bytes, host_reserve_bytes=workspace_bytes
            ),
        ).require_feasible()

    native_admission = owns_admission(calculator, maximum_host_bytes)
    if not native_admission:
        compatibility_admission()

    native = audit(
        problem,
        calculator,
        atoms,
        density,
        target_energy,
        charge=charge,
        multiplicity=multiplicity,
        maximum_host_bytes=maximum_host_bytes,
    )
    if native is not None:
        return native
    if native_admission:
        # The native metadata query did not admit this topology. No provider
        # was constructed; apply the old gate before trying compatibility.
        compatibility_admission()
    return _audit_target_physical_residual_python(
        problem,
        calculator,
        atoms,
        density,
        target_energy,
        charge=charge,
        multiplicity=multiplicity,
        maximum_host_bytes=maximum_host_bytes,
        started=started,
    )


def _audit_target_physical_residual_python(
    problem: TargetProblem,
    calculator: typing.Any,
    atoms: tuple[Atom, ...],
    density: np.ndarray,
    target_energy: float,
    *,
    charge: int,
    multiplicity: int,
    maximum_host_bytes: int,
    started: float,
) -> HFPhysicalResidualAudit:
    """Explicit missing-protocol/domain compatibility after bounded admission."""
    from generativeqc_compiler.dft import NativeAO

    unrestricted = problem.model.method == "uhf"
    fitted = calculator._density_fitting_mode != _native.DENSITY_FITTING_NONE
    approximation = "density_fitted" if fitted else "exact"
    with ExitStack() as stack:
        basis = stack.enter_context(
            NativeAO(
                atoms,
                calculator._basis,
                representation=calculator._representation_name,
                charge=charge,
                multiplicity=multiplicity,
            )
        )
        auxiliary = None
        if fitted:
            auxiliary_basis = (
                calculator._basis
                if calculator._auxiliary_basis is None
                else calculator._auxiliary_basis
            )
            auxiliary = stack.enter_context(
                NativeAO(
                    atoms,
                    auxiliary_basis,
                    representation=calculator._representation_name,
                    charge=charge,
                    multiplicity=multiplicity,
                )
            )
        fock_plan = stack.enter_context(
            FockPlan(
                basis,
                FockBuildSpec.hf(
                    "unrestricted" if unrestricted else "restricted",
                    coulomb=approximation,
                    exchange=approximation,
                    derivative_order=0,
                ),
                auxiliary=auxiliary,
                device=calculator._device_name,
                device_id=calculator._device_id,
                screening_tolerance=calculator._screening_tolerance,
                metric_relative_threshold=(
                    calculator._density_fitting_relative_threshold
                ),
                device_budget_bytes=calculator._density_fitting_memory_budget_bytes,
            )
        )
        evaluated_density = density if unrestricted else density[0]
        evaluation = fock_plan.evaluate(evaluated_density)
        operator_identity = fock_plan.identity
        execution_identity = fock_plan.execution_identity
    overlap = cross_overlap(
        calculator,
        calculator,
        atoms,
        charge=charge,
        multiplicity=multiplicity,
        maximum_bytes=maximum_host_bytes,
    )
    densities = density if unrestricted else density[:1]
    focks = evaluation.fock if unrestricted else evaluation.fock[None, :, :]
    residuals = np.asarray(
        [
            fock @ state @ overlap - overlap @ state @ fock
            for fock, state in zip(focks, densities, strict=True)
        ]
    )
    maximum = float(np.max(np.abs(residuals)))
    rms = float(np.sqrt(np.mean(residuals * residuals)))
    return HFPhysicalResidualAudit(
        model_identity=problem.model.identity,
        provider_identity=problem.provider_identity,
        operator_identity=operator_identity,
        execution_identity=execution_identity,
        density_sha256=sha256(density.tobytes()).hexdigest(),
        overlap_sha256=sha256(overlap.tobytes()).hexdigest(),
        maximum_commutator=maximum,
        rms_commutator=rms,
        fixed_density_energy=evaluation.energy,
        energy_difference=abs(evaluation.energy - target_energy),
        seconds=time.perf_counter() - started,
    )


def run_progressive_hf(
    plan: DeterministicHFPlan,
    source_calculator: typing.Any,
    target_calculator: typing.Any,
    atoms: typing.Iterable[typing.Any],
    *,
    charge: int = 0,
    multiplicity: int = 1,
    projection_policy: ProjectionPolicy | None = None,
    accuracy: AccuracyAssessment | None = None,
) -> ProgressiveHFResult:
    """Run the source proposal and always finish with the exact target calculator."""
    if not isinstance(plan, DeterministicHFPlan):
        raise TypeError("plan must be a DeterministicHFPlan")
    atoms = tuple(Atom.from_value(atom) for atom in atoms)
    current = make_deterministic_hf_plan(
        plan.problem,
        source_calculator,
        target_calculator,
        atoms,
        charge=charge,
        multiplicity=multiplicity,
        budget=plan.budget,
        source_estimated_cost_units=plan.stages[0].estimated_cost_units,
        target_estimated_cost_units=plan.stages[1].estimated_cost_units,
        source_error_evidence=plan.stages[0].error_evidence,
        target_error_evidence=plan.stages[1].error_evidence,
    )
    if current != plan:
        raise ValueError(
            "calculator state changed after the progressive plan was built"
        )
    if not has_any_protocol(target_calculator._library):
        raise RuntimeError(
            "selected native library lacks the progressive HF execution protocol; "
            "install a matching native library"
        )
    started = time.perf_counter()
    executions: list[StageExecution] = []
    if can_execute_natively(source_calculator, target_calculator, projection_policy):
        requested_properties = tuple(
            sorted({item.observable for item in plan.problem.accuracy.observables})
        )
        native_run = execute_progressive_hf(
            source_calculator,
            target_calculator,
            atoms,
            charge=charge,
            multiplicity=multiplicity,
            compute_forces="forces" in requested_properties,
            run_audit=True,
            maximum_host_bytes=plan.budget.maximum_host_bytes,
            maximum_verification_host_bytes=(
                plan.budget.maximum_verification_host_bytes
            ),
            projection_policy=projection_policy,
            problem=plan.problem,
        )
        execution_owner = native_run.execution_owner
        source_result = native_run.source
        target_result = native_run.target
        projection = native_run.projection
        target_density = native_run.target_density
        physical_audit = native_run.physical_audit
        physical_audit_error = native_run.physical_audit_error
        physical_audit_budget_exhausted = native_run.physical_audit_budget_exhausted
        source_setup_seconds = native_run.source_setup_seconds
        source_execution_seconds = native_run.source_execution_seconds
        target_setup_seconds = native_run.target_setup_seconds
        projection_seconds = native_run.projection_seconds
        target_seconds = native_run.target_execution_seconds
        target_cleanup_seconds = native_run.target_cleanup_seconds
        source_cleanup_seconds = native_run.source_cleanup_seconds
        verification_seconds = native_run.verification_seconds
        executions.append(
            StageExecution(
                plan.stages[0].stage_id,
                StageRole.INITIALIZATION,
                "succeeded" if source_result.succeeded else "failed",
                source_calculator.resolved_model(
                    atoms, charge=charge, multiplicity=multiplicity
                ).identity,
                source_result.basis_metadata["model_identity"],
                source_result.iterations,
                source_result.fock_builds,
                source_setup_seconds + source_execution_seconds,
                source_result.physical_residual_rms,
                projection["status"],
                source_result.restart_origin,
                source_result.status_message,
            )
        )
    else:
        projection = {
            "schema": "generativeqc.progressive_hf.transfer",
            "status": "not_attempted",
            "reason": None,
        }
        target_density = None
        physical_audit = None
        physical_audit_error = None
        physical_audit_budget_exhausted = False
        source_owner = target_owner = source_batch = target_batch = None
        source_result = target_result = None
        source_setup_seconds = source_execution_seconds = target_setup_seconds = 0.0
        target_seconds = projection_seconds = verification_seconds = 0.0
        source_cleanup_seconds = target_cleanup_seconds = 0.0

        def operation(event: HFEvent, failure_info: tuple) -> int | HFOperationResult:
            """Marshal one native-directed operation for custom/legacy calculators."""
            nonlocal \
                source_owner, \
                target_owner, \
                source_batch, \
                target_batch, \
                source_result, \
                target_result
            nonlocal \
                source_setup_seconds, \
                source_execution_seconds, \
                target_setup_seconds
            nonlocal target_seconds, projection_seconds, verification_seconds
            nonlocal \
                source_cleanup_seconds, \
                target_cleanup_seconds, \
                projection, \
                target_density
            nonlocal \
                physical_audit, \
                physical_audit_error, \
                physical_audit_budget_exhausted
            operation_started = time.perf_counter()
            native_owner_transfer = None
            if event == HFEvent.PREPARE_SOURCE:
                source_owner = source_calculator.prepare_batch(
                    [atoms], charges=[charge], multiplicities=[multiplicity]
                )
                source_batch = source_owner.__enter__()
                transfer = getattr(
                    source_batch, "_progressive_native_handle_transfer", None
                )
                native_owner_transfer = (
                    transfer(scheduler_library=target_calculator._library)
                    if callable(transfer)
                    else None
                )
                source_setup_seconds = time.perf_counter() - operation_started
            elif event == HFEvent.EXECUTE_SOURCE:
                source_result = source_batch.execute(
                    strict=False, properties=("energy",)
                ).items[0]
                source_execution_seconds = time.perf_counter() - operation_started
                if not source_result.succeeded:
                    projection["status"] = "skipped_failed_source"
                    projection["reason"] = source_result.status_message
                return int(source_result.succeeded)
            elif event == HFEvent.PREPARE_TARGET:
                target_owner = target_calculator.prepare_batch(
                    [atoms], charges=[charge], multiplicities=[multiplicity]
                )
                target_batch = target_owner.__enter__()
                transfer = getattr(
                    target_batch, "_progressive_native_handle_transfer", None
                )
                native_owner_transfer = (
                    transfer(scheduler_library=target_calculator._library)
                    if callable(transfer)
                    else None
                )
                target_setup_seconds = time.perf_counter() - operation_started
            elif event == HFEvent.PROJECT:
                try:
                    projection = initialize_from(
                        target_batch,
                        source_batch,
                        policy=projection_policy,
                        strict=False,
                        maximum_host_bytes=plan.budget.maximum_host_bytes,
                    )
                    item = projection["items"][0]
                    projection["status"] = (
                        "accepted" if item["accepted"] else "rejected"
                    )
                    projection["reason"] = item["reason"]
                except (MemoryError, ProjectionRejected) as error:
                    projection = {
                        "schema": "generativeqc.progressive_hf.transfer",
                        "status": "rejected",
                        "reason": str(error),
                    }
                projection_seconds = time.perf_counter() - operation_started
            elif event == HFEvent.EXECUTE_TARGET:
                executions.append(
                    StageExecution(
                        plan.stages[0].stage_id,
                        StageRole.INITIALIZATION,
                        "succeeded" if source_result.succeeded else "failed",
                        source_calculator.resolved_model(
                            atoms, charge=charge, multiplicity=multiplicity
                        ).identity,
                        source_result.basis_metadata["model_identity"],
                        source_result.iterations,
                        source_result.fock_builds,
                        source_setup_seconds + source_execution_seconds,
                        source_result.physical_residual_rms,
                        projection["status"],
                        source_result.restart_origin,
                        source_result.status_message,
                    )
                )
                requested_properties = tuple(
                    sorted(
                        {item.observable for item in plan.problem.accuracy.observables}
                    )
                )
                target_started = time.perf_counter()
                target_result = target_batch.execute(
                    strict=False, properties=requested_properties
                ).items[0]
                target_seconds = time.perf_counter() - target_started
                return int(target_result.succeeded) | (
                    2 if target_result.succeeded and target_result.converged else 0
                )
            elif event == HFEvent.RETAIN_TARGET:
                target_density = _retained_density(target_batch)
                return int(target_density is not None)
            elif event == HFEvent.CLOSE_TARGET:
                target_owner.__exit__(*failure_info)
                target_cleanup_seconds = time.perf_counter() - operation_started
            elif event == HFEvent.CLOSE_SOURCE:
                source_owner.__exit__(*failure_info)
                source_cleanup_seconds = time.perf_counter() - operation_started
            elif event == HFEvent.AUDIT_TARGET:
                try:
                    physical_audit = _audit_target_physical_residual(
                        plan.problem,
                        target_calculator,
                        atoms,
                        target_density,
                        target_result.energy,
                        charge=charge,
                        multiplicity=multiplicity,
                        maximum_host_bytes=plan.budget.maximum_verification_host_bytes,
                    )
                except MemoryError as error:
                    physical_audit_error = (
                        f"physical verification host budget exhausted: {error}"
                    )
                    physical_audit_budget_exhausted = True
                except (
                    ArithmeticError,
                    NotImplementedError,
                    RuntimeError,
                    ValueError,
                ) as error:
                    physical_audit_error = str(error)
                verification_seconds = time.perf_counter() - operation_started
            else:
                raise ValueError("unknown native progressive HF operation")
            if native_owner_transfer is not None:
                return HFOperationResult(native_owner=native_owner_transfer)
            return 0

        def guarded_operation(
            event: HFEvent, failure_info: tuple
        ) -> int | HFOperationResult:
            """Close an acquired owner if its preparation callback cannot complete."""
            try:
                return operation(event, failure_info)
            except BaseException as error:
                # Native ownership is published only after PREPARE returns. Keep
                # acquisition and its bookkeeping exception-safe until that handoff.
                if event in (HFEvent.PREPARE_SOURCE, HFEvent.PREPARE_TARGET):
                    owner = (
                        source_owner
                        if event == HFEvent.PREPARE_SOURCE
                        else target_owner
                    )
                    if owner is not None:
                        # Preserve the preparation failure, including cancellation.
                        with suppress(BaseException):
                            owner.__exit__(type(error), error, error.__traceback__)
                raise

        execution_owner = run_hf_schedule(target_calculator._library, guarded_operation)
    cleanup_seconds = target_cleanup_seconds + source_cleanup_seconds
    target_fock_builds = target_result.fock_builds
    if physical_audit is not None and target_fock_builds is not None:
        target_fock_builds += 1
    elif physical_audit_error is not None:
        target_fock_builds = None
    target_residual = (
        physical_audit.rms_commutator
        if physical_audit is not None
        else target_result.physical_residual_rms
    )
    executions.append(
        StageExecution(
            plan.stages[1].stage_id,
            StageRole.TARGET,
            "succeeded" if target_result.succeeded else "failed",
            target_calculator.resolved_model(
                atoms, charge=charge, multiplicity=multiplicity
            ).identity,
            target_result.basis_metadata["model_identity"],
            target_result.iterations,
            target_fock_builds,
            target_setup_seconds + target_seconds + verification_seconds,
            target_residual,
            "none",
            target_result.restart_origin,
            target_result.status_message,
        )
    )
    actual_model = target_calculator.resolved_model(
        atoms, charge=charge, multiplicity=multiplicity
    )
    actual_hashes = _provider_hashes(target_result.basis_metadata)
    execution_tuple = tuple(executions)
    verification = _finalize_hf_verification(
        plan.problem,
        plan.stages[1],
        target_result,
        actual_model,
        actual_hashes,
        plan.budget,
        execution_tuple,
        accuracy=accuracy,
        physical_audit=physical_audit,
        physical_audit_error=physical_audit_error,
        physical_audit_budget_exhausted=physical_audit_budget_exhausted,
        library=target_calculator._library,
    )
    diagnostics = {
        "schema": "generativeqc.progressive_hf",
        "version": 1,
        "execution_owner": execution_owner,
        "plan_identity": plan.identity,
        "source_seconds": executions[0].seconds,
        "source_setup_seconds": source_setup_seconds,
        "source_execution_seconds": source_execution_seconds,
        "projection_seconds": projection_seconds,
        "target_setup_seconds": target_setup_seconds,
        "target_execution_seconds": target_seconds,
        "final_verification_seconds": verification_seconds,
        "cleanup_seconds": cleanup_seconds,
        "target_seconds": executions[1].seconds,
        "total_seconds": time.perf_counter() - started,
        "projection": deepcopy(projection),
        "physical_residual_audit": (
            asdict(physical_audit)
            if physical_audit is not None
            else {"status": "unavailable", "reason": physical_audit_error}
        ),
        "verification_status": verification.status,
    }
    return ProgressiveHFResult(
        target_result,
        source_result,
        plan,
        execution_tuple,
        verification,
        diagnostics,
        target_density,
    )


@dataclass(frozen=True)
class AdaptiveHFPolicy:
    """Caller-owned conditioning, cost, budget, and hysteresis thresholds for adaptive HF.

    Governs whether the native progressive controller skips staging (target-only),
    stops at an earlier coarse source, or promotes through finer intermediate
    sources. Never relaxes exact target convergence or verification contracts.
    """

    enter_ratio: float = 1.2
    release_ratio: float = 0.8
    maximum_overlap_condition: float = 1.0e6
    maximum_condition_estimate: float = 10.0
    maximum_source_cost_fraction: float = 0.35
    minimum_target_ao: int = 16
    promotion_residual_target: float = 0.08
    reserved_target_iterations: int = 10
    start_active: bool = False

    def __post_init__(self) -> None:
        """Validate finite hysteresis, conditioning, cost-ratio, and reservation bounds."""
        for name in (
            "enter_ratio",
            "release_ratio",
            "maximum_overlap_condition",
            "maximum_condition_estimate",
            "maximum_source_cost_fraction",
            "promotion_residual_target",
        ):
            object.__setattr__(self, name, _positive(getattr(self, name), name))
        if self.enter_ratio <= 1.0:
            raise ValueError("enter_ratio must exceed 1.0")
        if self.release_ratio >= 1.0:
            raise ValueError("release_ratio must be below 1.0")
        if self.maximum_overlap_condition <= 1.0:
            raise ValueError("maximum_overlap_condition must exceed 1.0")
        if self.maximum_source_cost_fraction > 1.0:
            raise ValueError("maximum_source_cost_fraction must lie in (0, 1]")
        if self.promotion_residual_target > 1.0:
            raise ValueError("promotion_residual_target must lie in (0, 1]")
        if type(self.minimum_target_ao) is not int or self.minimum_target_ao < 0:
            raise ValueError("minimum_target_ao must be a nonnegative integer")
        if (
            type(self.reserved_target_iterations) is not int
            or self.reserved_target_iterations < 1
        ):
            raise ValueError("reserved_target_iterations must be a positive integer")
        if type(self.start_active) is not bool:
            raise TypeError("start_active must be boolean")

    def to_dict(self) -> dict:
        """Return a canonical dictionary representation of the adaptive policy."""
        return asdict(self)


@dataclass(frozen=True)
class AdaptiveHFPlan:
    """Bounded ordered candidate source schedule (0 to 4 stages) and mandatory exact target."""

    problem: TargetProblem
    source_stages: tuple[StagePlan, ...]
    target_stage: StagePlan
    budget: ProgressiveBudget = ProgressiveBudget(maximum_stages=5)
    policy: AdaptiveHFPolicy = AdaptiveHFPolicy()

    def __post_init__(self) -> None:
        """Validate candidate source count, target identity, tolerances, and bounds."""
        if (
            not isinstance(self.problem, TargetProblem)
            or not isinstance(self.budget, ProgressiveBudget)
            or not isinstance(self.policy, AdaptiveHFPolicy)
            or not isinstance(self.target_stage, StagePlan)
        ):
            raise TypeError(
                "AdaptiveHFPlan requires typed TargetProblem, StagePlan, ProgressiveBudget, and AdaptiveHFPolicy"
            )
        sources = tuple(self.source_stages)
        object.__setattr__(self, "source_stages", sources)
        if any(not isinstance(stage, StagePlan) for stage in sources):
            raise TypeError("source_stages must contain StagePlan instances")
        if len(sources) > 4:
            raise ValueError(
                "bounded adaptive HF supports at most 4 candidate source stages"
            )
        if len(sources) + 1 > self.budget.maximum_stages:
            raise ValueError(
                "planned adaptive stage count exceeds budget.maximum_stages"
            )
        if (
            self.policy.reserved_target_iterations
            > self.budget.maximum_total_iterations
        ):
            raise ValueError(
                "reserved_target_iterations cannot exceed budget.maximum_total_iterations"
            )
        if self.target_stage.role is not StageRole.TARGET:
            raise ValueError("target_stage must have StageRole.TARGET")
        if self.target_stage.transfer is not TransferOperation.NONE:
            raise ValueError("the final target stage cannot transfer onward")
        if self.target_stage.allowed_next_stages:
            raise ValueError("the final target stage cannot declare successor stages")
        if (
            self.target_stage.model != self.problem.model
            or self.target_stage.provider_identity != self.problem.provider_identity
            or self.target_stage.provider_hashes != self.problem.provider_hashes
        ):
            raise ValueError(
                "target stage must preserve the exact TargetProblem identity"
            )
        if self.target_stage.convergence != self.problem.convergence:
            raise ValueError("target stage changed target convergence requirements")
        if not self.target_stage.arithmetic.is_strict_target:
            raise ValueError("target stage must establish a strict FP64 target state")

        seen_ids = {self.target_stage.stage_id}
        for stage in sources:
            if stage.stage_id in seen_ids:
                raise ValueError("adaptive stage ids must be unique")
            seen_ids.add(stage.stage_id)
            if stage.role is not StageRole.INITIALIZATION:
                raise ValueError(
                    "candidate source stages must have StageRole.INITIALIZATION"
                )
            if stage.transfer is not TransferOperation.METRIC_PROJECTED_DENSITY:
                raise ValueError(
                    "candidate source stages must use metric density projection"
                )
            for name in (
                "method",
                "geometry_hash",
                "electron_count",
                "multiplicity",
                "charge",
                "hamiltonian",
            ):
                if getattr(stage.model, name) != getattr(self.problem.model, name):
                    raise ValueError(f"source stage changed target-compatible {name}")
            if (
                stage.convergence.energy_change < self.problem.convergence.energy_change
                or stage.convergence.density_rms < self.problem.convergence.density_rms
            ):
                raise ValueError(
                    "an adaptive initialization stage cannot be stricter than the target"
                )
            if (
                stage.convergence.maximum_iterations
                > self.budget.maximum_source_iterations
            ):
                raise ValueError(
                    "candidate source iteration limit exceeds budget.maximum_source_iterations"
                )
        for stage in (*sources, self.target_stage):
            for evidence in stage.error_evidence:
                if evidence.model_id != self.problem.model.identity:
                    raise ValueError(
                        "stage error evidence changed the requested target"
                    )
                if evidence.evaluated_model_id != stage.model.identity:
                    raise ValueError(
                        "stage error evidence names a different evaluated model"
                    )

    @property
    def identity(self) -> str:
        """Hash the target, candidate sources, budget, and adaptive policy into one identity."""
        return canonical_hash(
            {
                "schema": "generativeqc.adaptive_hf_plan/v1",
                "problem": self.problem.to_dict(),
                "source_stages": [
                    {
                        **asdict(stage),
                        "role": stage.role.value,
                        "transfer": stage.transfer.value,
                        "error_evidence": [
                            item.to_dict() for item in stage.error_evidence
                        ],
                    }
                    for stage in self.source_stages
                ],
                "target_stage": {
                    **asdict(self.target_stage),
                    "role": self.target_stage.role.value,
                    "transfer": self.target_stage.transfer.value,
                    "error_evidence": [
                        item.to_dict() for item in self.target_stage.error_evidence
                    ],
                },
                "budget": asdict(self.budget),
                "policy": self.policy.to_dict(),
            }
        )


def make_adaptive_hf_plan(
    problem: TargetProblem,
    source_calculators: typing.Sequence[typing.Any],
    target_calculator: typing.Any,
    atoms: typing.Iterable[typing.Any],
    *,
    charge: int = 0,
    multiplicity: int = 1,
    budget: ProgressiveBudget | None = None,
    policy: AdaptiveHFPolicy | None = None,
    source_estimated_cost_units: typing.Sequence[float | None] | None = None,
    target_estimated_cost_units: float | None = None,
    source_error_evidence: typing.Sequence[tuple[ErrorEvidence, ...]] | None = None,
    target_error_evidence: tuple[ErrorEvidence, ...] = (),
) -> AdaptiveHFPlan:
    """Resolve a bounded adaptive HF schedule (0 to 4 candidate sources plus exact target)."""
    if not isinstance(problem, TargetProblem):
        raise TypeError("problem must be a TargetProblem")
    atoms = tuple(Atom.from_value(atom) for atom in atoms)
    source_list = tuple(source_calculators)
    if len(source_list) > 4:
        raise ValueError(
            "bounded adaptive HF supports at most 4 candidate source stages"
        )
    if target_calculator._target_accuracy != problem.accuracy:
        raise ValueError(
            "target calculator does not carry the TargetProblem accuracy request"
        )
    current_target = TargetProblem.from_calculator(
        target_calculator,
        atoms,
        charge=charge,
        multiplicity=multiplicity,
        accuracy=problem.accuracy,
        physical_residual_tolerance=problem.convergence.physical_residual_rms,
    )
    if current_target != problem:
        raise ValueError(
            "target calculator no longer matches the TargetProblem snapshot"
        )
    if source_estimated_cost_units is None:
        costs: tuple[float | None, ...] = (None,) * len(source_list)
    else:
        costs = tuple(source_estimated_cost_units)
        if len(costs) != len(source_list):
            raise ValueError(
                "source_estimated_cost_units must match source_calculators length"
            )
    if source_error_evidence is None:
        evidences: tuple[tuple[ErrorEvidence, ...], ...] = ((),) * len(source_list)
    else:
        evidences = tuple(tuple(items) for items in source_error_evidence)
        if len(evidences) != len(source_list):
            raise ValueError(
                "source_error_evidence must match source_calculators length"
            )

    stage_ids = tuple(f"source-hf-{index}" for index in range(len(source_list)))
    source_stages: list[StagePlan] = []
    for index, calc in enumerate(source_list):
        metadata = calc.basis_metadata(atoms, charge=charge, multiplicity=multiplicity)
        allowed_next = (
            (stage_ids[index + 1], "target-hf")
            if index + 1 < len(source_list)
            else ("target-hf",)
        )
        source_stages.append(
            StagePlan(
                stage_ids[index],
                StageRole.INITIALIZATION,
                calc.resolved_model(atoms, charge=charge, multiplicity=multiplicity),
                metadata["model_identity"],
                _provider_hashes(metadata),
                _arithmetic(calc),
                _convergence(calc),
                TransferOperation.METRIC_PROJECTED_DENSITY,
                costs[index],
                evidences[index],
                allowed_next,
            )
        )
    target_stage = StagePlan(
        "target-hf",
        StageRole.TARGET,
        problem.model,
        problem.provider_identity,
        problem.provider_hashes,
        _arithmetic(target_calculator),
        problem.convergence,
        TransferOperation.NONE,
        target_estimated_cost_units,
        target_error_evidence,
    )
    resolved_budget = (
        ProgressiveBudget(maximum_stages=max(2, len(source_list) + 1))
        if budget is None
        else budget
    )
    resolved_policy = AdaptiveHFPolicy() if policy is None else policy
    return AdaptiveHFPlan(
        problem,
        tuple(source_stages),
        target_stage,
        resolved_budget,
        resolved_policy,
    )


@dataclass(frozen=True)
class AdaptiveProgressiveHFResult:
    """Adaptive progressive HF result with native decision provenance and strict verification."""

    target: BatchItemResult
    sources: tuple[BatchItemResult | None, ...]
    plan: AdaptiveHFPlan
    executions: tuple[StageExecution, ...]
    verification: FinalVerification
    decision: str
    reason: str
    selected_source_index: int | None
    diagnostics: dict
    target_density: np.ndarray | None

    @property
    def succeeded(self) -> bool:
        """Report whether the adaptive progressive result passed final target verification."""
        return self.verification.succeeded


def run_adaptive_progressive_hf(
    plan: AdaptiveHFPlan,
    source_calculators: typing.Sequence[typing.Any],
    target_calculator: typing.Any,
    atoms: typing.Iterable[typing.Any],
    *,
    charge: int = 0,
    multiplicity: int = 1,
    projection_policy: ProjectionPolicy | None = None,
    accuracy: AccuracyAssessment | None = None,
) -> AdaptiveProgressiveHFResult:
    """Execute the bounded adaptive HF schedule natively and verify the exact target."""
    if not isinstance(plan, AdaptiveHFPlan):
        raise TypeError("plan must be an AdaptiveHFPlan")
    atoms = tuple(Atom.from_value(atom) for atom in atoms)
    source_list = tuple(source_calculators)
    if len(source_list) != len(plan.source_stages):
        raise ValueError("source_calculators length must match plan.source_stages")
    current = make_adaptive_hf_plan(
        plan.problem,
        source_list,
        target_calculator,
        atoms,
        charge=charge,
        multiplicity=multiplicity,
        budget=plan.budget,
        policy=plan.policy,
        source_estimated_cost_units=tuple(
            stage.estimated_cost_units for stage in plan.source_stages
        ),
        target_estimated_cost_units=plan.target_stage.estimated_cost_units,
        source_error_evidence=tuple(
            stage.error_evidence for stage in plan.source_stages
        ),
        target_error_evidence=plan.target_stage.error_evidence,
    )
    if current != plan:
        raise ValueError(
            "calculator state changed after the adaptive progressive plan was built"
        )
    started = time.perf_counter()
    requested_properties = tuple(
        sorted({item.observable for item in plan.problem.accuracy.observables})
    )
    native_run = execute_adaptive_progressive_hf(
        plan,
        source_list,
        target_calculator,
        atoms,
        charge=charge,
        multiplicity=multiplicity,
        compute_forces="forces" in requested_properties,
        run_audit=True,
        projection_policy=projection_policy,
    )
    executions: list[StageExecution] = []
    source_cleanup_seconds = 0.0
    for idx, (src_item, src_record) in enumerate(
        zip(native_run.sources, native_run.source_records, strict=True)
    ):
        source_cleanup_seconds += src_record["cleanup_seconds"]
        if src_item is None:
            continue
        stage = plan.source_stages[idx]
        executions.append(
            StageExecution(
                stage.stage_id,
                StageRole.INITIALIZATION,
                "succeeded" if src_item.succeeded else "failed",
                stage.model.identity,
                src_item.basis_metadata["model_identity"],
                src_item.iterations,
                src_item.fock_builds,
                src_record["setup_seconds"] + src_record["execution_seconds"],
                src_item.physical_residual_rms,
                src_record["disposition"],
                src_item.restart_origin,
                src_item.status_message,
            )
        )
    target_result = native_run.target
    physical_audit = native_run.physical_audit
    physical_audit_error = native_run.physical_audit_error
    physical_audit_budget_exhausted = native_run.physical_audit_budget_exhausted
    target_fock_builds = target_result.fock_builds
    if physical_audit is not None and target_fock_builds is not None:
        target_fock_builds += 1
    elif physical_audit_error is not None:
        target_fock_builds = None
    target_residual = (
        physical_audit.rms_commutator
        if physical_audit is not None
        else target_result.physical_residual_rms
    )
    executions.append(
        StageExecution(
            plan.target_stage.stage_id,
            StageRole.TARGET,
            "succeeded" if target_result.succeeded else "failed",
            target_calculator.resolved_model(
                atoms, charge=charge, multiplicity=multiplicity
            ).identity,
            target_result.basis_metadata["model_identity"],
            target_result.iterations,
            target_fock_builds,
            native_run.target_setup_seconds
            + native_run.target_execution_seconds
            + native_run.verification_seconds,
            target_residual,
            "none",
            target_result.restart_origin,
            target_result.status_message,
        )
    )
    actual_model = target_calculator.resolved_model(
        atoms, charge=charge, multiplicity=multiplicity
    )
    actual_hashes = _provider_hashes(target_result.basis_metadata)
    execution_tuple = tuple(executions)
    verification = _finalize_hf_verification(
        plan.problem,
        plan.target_stage,
        target_result,
        actual_model,
        actual_hashes,
        plan.budget,
        execution_tuple,
        accuracy=accuracy,
        physical_audit=physical_audit,
        physical_audit_error=physical_audit_error,
        physical_audit_budget_exhausted=physical_audit_budget_exhausted,
        library=target_calculator._library,
    )
    diagnostics = {
        "schema": "generativeqc.adaptive_progressive_hf",
        "version": 1,
        "execution_owner": native_run.execution_owner,
        "plan_identity": plan.identity,
        "decision": native_run.decision,
        "reason": native_run.reason,
        "decision_detail": native_run.decision_detail,
        "selected_source_index": native_run.selected_source_index,
        "hysteresis_active_final": native_run.hysteresis_active_final,
        "target_overlap_condition_number": native_run.target_overlap_condition_number,
        "preflight_seconds": native_run.preflight_seconds,
        "final_projection_seconds": native_run.final_projection_seconds,
        "target_setup_seconds": native_run.target_setup_seconds,
        "target_execution_seconds": native_run.target_execution_seconds,
        "final_verification_seconds": native_run.verification_seconds,
        "cleanup_seconds": source_cleanup_seconds + native_run.target_cleanup_seconds,
        "total_seconds": time.perf_counter() - started,
        "total_iterations": native_run.total_iterations,
        "total_fock_builds": native_run.total_fock_builds,
        "sources": deepcopy(list(native_run.source_records)),
        "projection": deepcopy(native_run.projection),
        "physical_residual_audit": (
            asdict(physical_audit)
            if physical_audit is not None
            else {"status": "unavailable", "reason": physical_audit_error}
        ),
        "verification_status": verification.status,
    }
    return AdaptiveProgressiveHFResult(
        target=target_result,
        sources=native_run.sources,
        plan=plan,
        executions=execution_tuple,
        verification=verification,
        decision=native_run.decision,
        reason=native_run.reason,
        selected_source_index=native_run.selected_source_index,
        diagnostics=diagnostics,
        target_density=native_run.target_density,
    )
