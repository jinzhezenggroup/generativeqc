"""Production manifest parsing and profile resolution for integral codegen.

This module owns production-profile schema validation and resolves accepted
kernel selections for a concrete CUDA target.  Source emission, registry
serialization, bundle writing, and compile-cost policy stay outside this owner.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import TYPE_CHECKING, cast

from generativeqc_compiler.common.cuda_target import (
    CudaTargetInfo,
    cuda_target_info,
    normalize_cuda_architecture,
)

from .capabilities import (
    normalize_capabilities,
    normalize_capability_architectures,
)
from .cuda_schedule import (
    AlgebraForm,
    AlgebraFusion,
    AlgebraOrdering,
    AlgebraPlacement,
    PairOrientation,
    PairStorage,
    ScheduleIR,
    ScheduleKind,
)
from .fused_schedule import build_fused_shell_plan
from .ir import KernelConsumer, build_integral_ir
from .production_contracts import (
    RYS_TASK_FOCK_CLASS_SETS,
    AotPackaging,
    ForceExecutionPolicy,
)
from .production_selection import _SUPPORTED_RECURRENCES, KernelSelection
from .shell_spec import FUSED_SHELL_SPEC_BY_NAME, ShellClassSpec
from .specialize import specialize_fock_integral, specialize_integral_ir

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path


class ProfileMatch(str, Enum):
    """How a production manifest profile was selected for a build target."""

    EXACT = "exact"
    COMPATIBLE = "compatible"
    PORTABLE = "portable"


@dataclass(frozen=True, slots=True)
class ResolvedProductionProfile:
    """Manifest resolution result for one concrete CUDA compile target."""

    target: CudaTargetInfo
    profile: str
    match: ProfileMatch
    tuned: bool
    selections: tuple[KernelSelection, ...]
    cuda_toolkit: str
    preferred_rys_task_fock_shell_classes: tuple[str, ...] | None = None
    packaging: AotPackaging = field(default_factory=AotPackaging)
    force_policy: ForceExecutionPolicy = field(default_factory=ForceExecutionPolicy)
    prefer_rys_task_fock: bool = False
    # Build intent is diagnostic, not part of the resolved scientific policy.
    requested_profile: str = field(default="auto", compare=False)

    @property
    def portable(self) -> bool:
        """Return whether execution intentionally uses the generic fallback."""

        return self.match == ProfileMatch.PORTABLE


def _profile_kind(name: str, profile: dict[str, object]) -> str:
    """Return the explicit or backward-compatible profile kind."""

    configured = profile.get("kind")
    if isinstance(configured, str):
        return configured
    return "portable" if name in ("portable", "portable_cuda") else "tuned"


def _qualified_rys_task_classes(
    profile: dict[str, object], *, architecture: str
) -> tuple[str, ...] | None:
    """Read explicit class preferences and their declared evidence scope.

    A literal list is an explicit all-target experiment. A named class set or
    scoped list can bind evidence to particular targets without consulting the
    portable/tuned label. None retains the bounded shared candidate preference.
    """

    if "preferred_rys_task_fock_shell_classes" not in profile:
        return None
    raw = profile["preferred_rys_task_fock_shell_classes"]
    targets = None
    if isinstance(raw, dict):
        if set(raw) - {"class_set", "classes", "architectures"}:
            raise ValueError("unknown Rys-task preference field")
        if ("class_set" in raw) == ("classes" in raw):
            raise ValueError("Rys-task preference requires classes or class_set")
        targets = raw.get("architectures")
        if "architectures" in raw:
            if not isinstance(targets, list) or any(
                not isinstance(name, str) for name in targets
            ):
                raise TypeError("Rys-task preference architectures must be a list")
            targets = [normalize_cuda_architecture(name) for name in targets]
            if len(targets) != len(set(targets)):
                raise ValueError("duplicate Rys-task preference architecture")
        if "class_set" in raw:
            name = raw["class_set"]
            if not isinstance(name, str) or name not in RYS_TASK_FOCK_CLASS_SETS:
                raise ValueError("unknown Rys-task Fock class set")
            raw = list(RYS_TASK_FOCK_CLASS_SETS[name])
        else:
            raw = raw["classes"]
    if not isinstance(raw, list) or any(
        not isinstance(name, str) or not name for name in raw
    ):
        raise TypeError(
            "preferred Rys-task Fock classes must be a list of nonempty names"
        )
    if len(raw) != len(set(raw)):
        raise ValueError("preferred Rys-task Fock classes contain duplicates")
    return tuple(raw) if targets is None or architecture in targets else None


def _packaging_policy(profile: dict[str, object]) -> AotPackaging:
    """Validate family-level build intent without inferring it from tuning."""
    if {"optional_fock_variants", "compile_derivative_shells"} & profile.keys():
        raise ValueError("use explicit packaging.fock_variants/derivative_shells")
    raw = profile.get("packaging", {})
    if not isinstance(raw, dict):
        raise TypeError("packaging must be an object")
    if set(raw) - {"fock_variants", "derivative_shells"}:
        raise ValueError("unknown packaging policy")
    variants = raw.get("fock_variants", sorted(AotPackaging().fock_variants))
    if not isinstance(variants, list) or any(
        not isinstance(name, str) for name in variants
    ):
        raise TypeError("packaging.fock_variants must be a list of names")
    if len(variants) != len(set(variants)):
        raise ValueError("duplicate optional Fock family")
    return AotPackaging(
        fock_variants=frozenset(variants),
        derivative_shells=raw.get("derivative_shells", False),
    )


def _force_execution_policy(profile: dict[str, object]) -> ForceExecutionPolicy:
    """Deserialize only an explicit native execution contract."""
    raw = profile.get("force_policy", {})
    if not isinstance(raw, dict):
        raise TypeError("force_policy must be an object")
    if set(raw) - {"small_work_angular_queue", "require_bounded_spd_coverage"}:
        raise ValueError("unknown force execution policy")
    return ForceExecutionPolicy(**raw)


def _profile_compatible(
    name: str,
    profile: dict[str, object],
    architecture: str,
) -> bool:
    """Return whether a non-portable profile explicitly accepts a target."""

    if name == architecture:
        return True
    compatible = profile.get("compatible_architectures", ())
    if isinstance(compatible, list) and architecture in compatible:
        return True
    capabilities = profile.get("compatible_compute_capabilities", ())
    if not isinstance(capabilities, list):
        return False
    major, minor = cuda_target_info(architecture).compute_capability
    accepted = {
        architecture,
        f"{major}.{minor}",
        f"{major}.x",
        f"sm_{major}x",
    }
    return any(item in accepted for item in capabilities if isinstance(item, str))


def _portable_profile(
    architectures: dict[str, object],
) -> tuple[str, dict[str, object]] | None:
    """Return the single manifest portable profile, if one is declared."""

    portable = []
    for name, raw_profile in architectures.items():
        if (
            isinstance(raw_profile, dict)
            and _profile_kind(name, raw_profile) == "portable"
        ):
            portable.append((name, raw_profile))
    if len(portable) > 1:
        raise ValueError("production manifest declares multiple portable profiles")
    return portable[0] if portable else None


def _resolve_profile_payload(
    payload: dict[str, object],
    architecture: str,
    requested_profile: str,
) -> tuple[str, dict[str, object], ProfileMatch]:
    """Prefer qualified schedules and retain portable CUDA for other targets.

    Missing tuning evidence is a performance property, not a hardware support
    boundary. Explicit profile requests still reject incompatible schedules.
    """

    architectures = payload.get("architectures")
    if not isinstance(architectures, dict):
        raise TypeError("v2 production manifest requires architectures")

    if requested_profile in ("portable", "portable_cuda"):
        portable = _portable_profile(architectures)
        if portable is None:
            return (
                "portable_cuda",
                {"kind": "portable", "kernels": []},
                ProfileMatch.PORTABLE,
            )
        return portable[0], portable[1], ProfileMatch.PORTABLE

    if requested_profile != "auto":
        raw_profile = architectures.get(requested_profile)
        if not isinstance(raw_profile, dict):
            raise ValueError(
                f"production manifest has no profile {requested_profile!r}"
            )
        kind = _profile_kind(requested_profile, raw_profile)
        if kind == "portable":
            return requested_profile, raw_profile, ProfileMatch.PORTABLE
        if not _profile_compatible(requested_profile, raw_profile, architecture):
            raise ValueError(
                f"profile {requested_profile!r} is incompatible with {architecture}"
            )
        match = (
            ProfileMatch.EXACT
            if requested_profile == architecture
            else ProfileMatch.COMPATIBLE
        )
        return requested_profile, raw_profile, match

    exact = architectures.get(architecture)
    if isinstance(exact, dict) and _profile_kind(architecture, exact) != "portable":
        return architecture, exact, ProfileMatch.EXACT
    compatible = [
        (name, raw_profile)
        for name, raw_profile in architectures.items()
        if isinstance(raw_profile, dict)
        and _profile_kind(name, raw_profile) != "portable"
        and _profile_compatible(name, raw_profile, architecture)
    ]
    if len(compatible) > 1:
        names = ", ".join(name for name, _ in compatible)
        raise ValueError(
            f"multiple production profiles are compatible with {architecture}: {names}"
        )
    if compatible:
        return compatible[0][0], compatible[0][1], ProfileMatch.COMPATIBLE
    # Reuse the explicit portable resolver so auto has the same manifest
    # validation and truthful untuned metadata, including custom manifests.
    return _resolve_profile_payload(payload, architecture, "portable_cuda")


def _validate_measured_target(
    profile_name: str,
    profile: dict[str, object],
    target: CudaTargetInfo,
    match: ProfileMatch,
) -> None:
    """Reject stale exact-profile capability or generator-ABI metadata."""

    generator_abi = profile.get("generator_abi", target.generator_abi)
    if int(cast("str | int | float", generator_abi)) != target.generator_abi:
        raise ValueError(
            f"profile {profile_name!r} uses generator ABI {generator_abi}, "
            f"expected {target.generator_abi}"
        )
    if match != ProfileMatch.EXACT:
        return
    measured = profile.get("target")
    if measured is None:
        return
    if not isinstance(measured, dict):
        raise TypeError("profile target metadata must be a JSON object")
    expected: dict[str, object] = {
        "compute_capability": (
            f"{target.compute_capability_major}.{target.compute_capability_minor}"
        ),
        "warp_size": target.warp_size,
        "maximum_threads_per_block": target.maximum_threads_per_block,
        "maximum_threads_per_sm": target.maximum_threads_per_sm,
        "maximum_blocks_per_sm": target.maximum_blocks_per_sm,
        "registers_per_sm": target.registers_per_sm,
        "maximum_registers_per_thread": target.maximum_registers_per_thread,
        "shared_memory_per_block": target.shared_memory_per_block,
        "shared_memory_per_block_optin": target.shared_memory_per_block_optin,
        "shared_memory_per_sm": target.shared_memory_per_sm,
    }
    for key, value in expected.items():
        if key in measured and measured[key] != value:
            raise ValueError(
                f"profile {profile_name!r} target field {key} does not "
                f"match catalog value {value!r}"
            )


def _schedule_from_payload(payload: object) -> ScheduleIR:
    """Validate one explicit architecture-tuned schedule record."""

    if not isinstance(payload, dict):
        raise TypeError("kernel schedule must be a JSON object")
    try:
        return ScheduleIR(
            kind=ScheduleKind(payload["kind"]),
            block_threads=int(payload["block_threads"]),
            component_tile=int(payload["component_tile"]),
            tasks_per_warp=int(payload.get("tasks_per_warp", 1)),
            shared_coulomb=bool(payload.get("shared_coulomb", True)),
            pair_orientation=PairOrientation(
                payload.get("pair_orientation", PairOrientation.CANONICAL.value)
            ),
            pair_storage=PairStorage(
                payload.get("pair_storage", PairStorage.MATERIALIZED.value)
            ),
            algebra_placement=AlgebraPlacement(
                payload.get(
                    "algebra_placement",
                    AlgebraPlacement.MATERIALIZED_CSE.value,
                )
            ),
            algebra_ordering=AlgebraOrdering(
                payload.get(
                    "algebra_ordering",
                    AlgebraOrdering.TOPOLOGICAL.value,
                )
            ),
            algebra_fusion=AlgebraFusion(
                payload.get(
                    "algebra_fusion",
                    AlgebraFusion.SEPARATE.value,
                )
            ),
            algebra_form=AlgebraForm(
                payload.get(
                    "algebra_form",
                    AlgebraForm.BINARY.value,
                )
            ),
            unroll_pair_terms=bool(payload.get("unroll_pair_terms", True)),
            mixed_pair_products_fp64=cast(
                "bool", payload.get("mixed_pair_products_fp64", False)
            ),
            fock_shared_rys_xy=cast("bool", payload.get("fock_shared_rys_xy", False)),
            fock_shared_rys_weighted_z=cast(
                "bool", payload.get("fock_shared_rys_weighted_z", False)
            ),
            minimum_blocks_per_sm=int(payload.get("minimum_blocks_per_sm", 0)),
            maximum_registers=int(payload.get("maximum_registers", 0)),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("invalid production kernel schedule") from error


def _default_architecture(payload: dict[str, object]) -> str:
    """Resolve an unambiguous default architecture from a v2 manifest."""

    configured = payload.get("default_architecture")
    if isinstance(configured, str):
        return configured
    architectures = payload.get("architectures")
    if isinstance(architectures, dict) and len(architectures) == 1:
        return next(iter(architectures))
    raise ValueError(
        "multi-architecture production manifest requires default_architecture"
    )


def _recurrence_from_row(
    spec: ShellClassSpec,
    row: Mapping[str, object],
    consumers: tuple[KernelConsumer, ...],
) -> str:
    """Validate and normalize a manifest row's integral recurrence.

    Recurrence is scientific lowering intent rather than a CUDA schedule
    property.  Keeping this check at the manifest boundary makes an invalid
    force/Fock combination fail before any source generation is attempted.
    The default preserves the schema's historical subset/Wick lowering.
    """

    name = spec.name
    recurrence = row.get("recurrence", "subset_wick")
    if not isinstance(recurrence, str):
        # Manifest validation consistently reports malformed rows as
        # ``ValueError`` so callers can handle schema failures uniformly.
        raise ValueError(  # noqa: TRY004
            f"{name} recurrence must be a string"
        )
    if recurrence not in _SUPPORTED_RECURRENCES:
        supported = ", ".join(sorted(_SUPPORTED_RECURRENCES))
        raise ValueError(
            f"{name} has unsupported recurrence {recurrence!r}; "
            f"expected one of {supported}"
        )
    # Construct the mathematical IR at the manifest boundary so an incorrect
    # fixed-root count or force/Fock combination fails independently of CUDA
    # scheduling and without a shell-name eligibility table.
    build_integral_ir(spec, consumers, recurrence=recurrence)
    return recurrence


def _resident_force_recurrence_from_row(
    name: str,
    row: Mapping[str, object],
    consumers: tuple[KernelConsumer, ...],
) -> str | None:
    """Validate an optional force-only resident lowering beside a row.

    Resident ppps is an additional launch route, not a replacement for the
    ordinary force/Fock selection.  Keeping the opt-in on the same manifest
    row prevents duplicate shell-class metadata and leaves the existing
    force/Fock wrapper available as a safe fallback.
    """

    recurrence = row.get("resident_force_recurrence")
    if recurrence is None:
        return None
    if name != "ppps":
        raise ValueError(f"{name} does not support a resident force recurrence")
    if KernelConsumer.FORCE not in consumers:
        raise ValueError(
            f"{name} resident force recurrence requires the force consumer"
        )
    if not isinstance(recurrence, str):
        # Keep the public manifest-loading error type stable; this is a
        # schema/value failure even though the offending value has a bad type.
        raise ValueError(  # noqa: TRY004
            f"{name} resident_force_recurrence must be a string"
        )
    if recurrence != "rys3":
        raise ValueError(f"{name} resident force recurrence must be rys3")
    return recurrence


def _optional_nonnegative_number(
    name: str, row: Mapping[str, object], field: str
) -> float | int | None:
    """Validate optional compiler provenance attached to a manifest row."""

    value = row.get(field)
    if value is None:
        return None
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or value < 0
    ):
        raise ValueError(f"{name} {field} must be a finite non-negative number")
    return value


def _capabilities_from_row(
    name: str, row: Mapping[str, object]
) -> tuple[frozenset[str], tuple[tuple[str, tuple[str, ...]], ...]]:
    """Validate manifest-scoped packaging without limiting algorithm legality.

    A portable profile can share schedules without shipping every companion on
    every target. Unscoped capabilities retain their explicit opt-in semantics;
    scoped ones are available only on the targets declared by that manifest.
    Preserve scopes in the selection so retargeting cannot transfer availability.
    """
    capabilities = normalize_capabilities(name, row.get("capabilities"))
    scopes = normalize_capability_architectures(
        name, row.get("capability_architectures", {})
    )
    for capability, _targets in scopes:
        if capability not in capabilities:
            raise ValueError(
                f"{name} capability_architectures requires declared capability "
                f"{capability!r}"
            )
    return capabilities, scopes


def _selections_from_rows(
    rows: object,
    *,
    architecture: str,
    profile: str,
    tuned: bool,
    target: CudaTargetInfo,
) -> tuple[KernelSelection, ...]:
    """Validate explicit manifest rows for one resolved build target."""

    if not isinstance(rows, list):
        raise TypeError("architecture profile requires a kernels list")
    selections = []
    seen = set()
    for row in rows:
        if not isinstance(row, dict):
            raise TypeError("production kernel entry must be a JSON object")
        name = row.get("shell_class")
        if not isinstance(name, str) or name not in FUSED_SHELL_SPEC_BY_NAME:
            raise ValueError(f"unsupported production shell class {name!r}")
        if name in seen:
            raise ValueError(f"duplicate production shell class {name!r}")
        spec = FUSED_SHELL_SPEC_BY_NAME[name]
        raw_consumers = row.get("consumers", [KernelConsumer.FORCE.value])
        if not isinstance(raw_consumers, list) or not raw_consumers:
            raise ValueError(f"{name} requires a non-empty consumers list")
        try:
            consumers = tuple(KernelConsumer(item) for item in raw_consumers)
        except ValueError as error:
            raise ValueError(f"{name} has an unsupported consumer") from error
        recurrence = _recurrence_from_row(spec, row, consumers)
        capabilities, capability_architectures = _capabilities_from_row(name, row)
        resident_force_recurrence = _resident_force_recurrence_from_row(
            name, row, consumers
        )
        schedule_payload = row.get("schedule")
        if schedule_payload is None:
            schedule = build_fused_shell_plan(
                spec,
                consumers=consumers,
                recurrence=recurrence,
                target=target,
            ).schedule
        else:
            schedule = _schedule_from_payload(schedule_payload)
            # Build the complete IR now so component coverage and block limits
            # fail during manifest loading rather than CUDA compilation.
            build_fused_shell_plan(
                spec,
                consumers=consumers,
                schedule=schedule,
                recurrence=recurrence,
                target=target,
            )
        fock_schedule_payload = row.get("fock_schedule")
        fock_recurrence = row.get("fock_recurrence")
        independent_fock = None
        if fock_recurrence is not None:
            if not isinstance(fock_recurrence, str):
                raise ValueError(f"{name} fock_recurrence must be a string")
            independent_fock = specialize_integral_ir(
                build_integral_ir(spec, consumers, recurrence=recurrence),
                consumers=(KernelConsumer.FOCK,),
                recurrence=fock_recurrence,
            )
        if fock_schedule_payload is None:
            if independent_fock is not None:
                fock_schedule = build_fused_shell_plan(
                    spec, integral=independent_fock, target=target
                ).schedule
            elif (
                KernelConsumer.FOCK in consumers
                and schedule.kind == ScheduleKind.THREAD_TASKS
            ):
                # A force-owned thread mapping may need a distinct value-only
                # companion.  Derive that companion from the shared IntegralIR
                # specialization contract instead of spelling out a recurrence
                # pair in production-profile parsing.
                shared_integral = build_integral_ir(
                    spec,
                    consumers,
                    recurrence=recurrence,
                )
                fock_integral = specialize_fock_integral(shared_integral)
                fock_schedule = build_fused_shell_plan(
                    spec,
                    integral=fock_integral,
                    target=target,
                ).schedule
                if schedule.mixed_pair_products_fp64:
                    fock_schedule = replace(
                        fock_schedule, mixed_pair_products_fp64=True
                    )
            else:
                fock_schedule = None
        else:
            if KernelConsumer.FOCK not in consumers:
                raise ValueError(f"{name} fock_schedule requires a Fock consumer")
            fock_schedule = _schedule_from_payload(fock_schedule_payload)
            # Validate the retained value route through the same specialization
            # used by emission; the profile layer does not own recurrence policy.
            shared_integral = build_integral_ir(
                spec,
                consumers,
                recurrence=recurrence,
            )
            fock_integral = (
                independent_fock
                if independent_fock is not None
                else specialize_fock_integral(shared_integral)
            )
            build_fused_shell_plan(
                spec,
                schedule=fock_schedule,
                integral=fock_integral,
                target=target,
            )

        selections.append(
            KernelSelection(
                architecture=architecture,
                spec=spec,
                consumers=consumers,
                schedule=schedule,
                profile=profile,
                tuned=tuned,
                recurrence=recurrence,
                resident_force_recurrence=resident_force_recurrence,
                fock_schedule=fock_schedule,
                fock_recurrence=fock_recurrence,
                fock_route=cast("str", row.get("fock_route", "paged")),
                capabilities=capabilities,
                capability_architectures=capability_architectures,
                runtime_seconds=_optional_nonnegative_number(
                    name, row, "runtime_seconds"
                ),
                compile_seconds=_optional_nonnegative_number(
                    name, row, "compile_seconds"
                ),
                source_bytes=cast(
                    "int | None",
                    _optional_nonnegative_number(name, row, "source_bytes"),
                ),
                object_bytes=cast(
                    "int | None",
                    _optional_nonnegative_number(name, row, "object_bytes"),
                ),
            )
        )
        seen.add(name)
    return tuple(selections)


def resolve_production_profile(
    path: Path,
    architecture: str | None = None,
    profile: str = "auto",
) -> ResolvedProductionProfile:
    """Resolve a schema-v2 profile without inventing architecture qualification.

    An explicit build target overrides the manifest default. Only omitted
    targets need an unambiguous manifest default; untuned targets retain the
    generic CUDA fallback rather than inheriting another GPU's tuning evidence.
    """

    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError("production shell manifest must be a JSON object")
    if payload.get("schema_version") != 2:
        raise ValueError(
            "unsupported production shell manifest schema; use schema_version 2 "
            "with explicit architecture profiles"
        )
    selected_architecture = normalize_cuda_architecture(
        architecture if architecture is not None else _default_architecture(payload)
    )
    target = cuda_target_info(selected_architecture)
    profile_name, profile_payload, match = _resolve_profile_payload(
        payload,
        selected_architecture,
        profile,
    )
    _validate_measured_target(profile_name, profile_payload, target, match)
    tuned = (
        match == ProfileMatch.EXACT
        and _profile_kind(profile_name, profile_payload) == "tuned"
    )
    rows = profile_payload.get("kernels", [])
    selections = _selections_from_rows(
        rows,
        architecture=selected_architecture,
        profile=profile_name,
        tuned=tuned,
        target=target,
    )
    toolkit = profile_payload.get("cuda_toolkit", "")
    if not isinstance(toolkit, str):
        raise TypeError("profile cuda_toolkit must be a string")
    preference = profile_payload.get("prefer_rys_task_fock", False)
    if not isinstance(preference, bool):
        raise TypeError("profile prefer_rys_task_fock must be a boolean")
    return ResolvedProductionProfile(
        target=target,
        profile=profile_name,
        match=match,
        tuned=tuned,
        selections=selections,
        cuda_toolkit=toolkit,
        packaging=_packaging_policy(profile_payload),
        force_policy=_force_execution_policy(profile_payload),
        prefer_rys_task_fock=preference,
        requested_profile=profile,
        preferred_rys_task_fock_shell_classes=_qualified_rys_task_classes(
            profile_payload, architecture=selected_architecture
        ),
    )


def load_production_kernel_selections(
    path: Path,
    architecture: str | None = None,
    profile: str = "auto",
) -> tuple[KernelSelection, ...]:
    """Load safe production selections for one concrete CUDA target."""

    return resolve_production_profile(path, architecture, profile).selections


def load_production_manifest(
    path: Path,
    architecture: str | None = None,
    profile: str = "auto",
) -> tuple[ShellClassSpec, ...]:
    """Compatibility view returning classes with generated force consumers."""

    return tuple(
        selection.spec
        for selection in load_production_kernel_selections(path, architecture, profile)
        if KernelConsumer.FORCE in selection.consumers
    )


def load_production_fock_manifest(
    path: Path,
    architecture: str | None = None,
    profile: str = "auto",
) -> tuple[ShellClassSpec, ...]:
    """Compatibility view returning classes with generated Fock consumers."""

    return tuple(
        selection.spec
        for selection in load_production_kernel_selections(path, architecture, profile)
        if KernelConsumer.FOCK in selection.consumers
    )


def _profile_identifier(value: str) -> str:
    """Return a stable C/CMake identifier for a profile or architecture."""

    if re.fullmatch(r"sm_[0-9]+", value):
        return value.replace("_", "")
    identifier = re.sub(r"[^0-9A-Za-z]+", "_", value).strip("_").lower()
    if not identifier:
        raise ValueError("profile identifier cannot be empty")
    return identifier
