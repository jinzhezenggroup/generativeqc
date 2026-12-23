"""Internal native descriptor, system, basis, and diagnostic helpers for Calculator."""

from __future__ import annotations

import ctypes
import typing
from typing import TYPE_CHECKING

from . import _generated_methods as _method_manifest
from . import _native
from ._api_types import (
    Atom,
    Primitive,
    Shell,
)
from ._model_resolution import (
    snapshot_basis as _snapshot_basis,
)
from .accuracy import AccuracyAssessment
from .basis import BasisSet
from .basis_capabilities import (
    resolved_basis_metadata,
)
from .elements import checked_integer
from .profiles import canonical_hash

if TYPE_CHECKING:
    from collections.abc import Sequence
    from types import ModuleType


def _calc_mod() -> ModuleType:
    """Resolve calculator module lazily so monkeypatches on calculator globals apply."""
    from . import calculator

    return calculator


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


_RESTRICTED_CORRELATED_METHODS = frozenset(
    (
        _native.METHOD_MP2,
        _native.METHOD_RCCSD,
        _native.METHOD_RCCSD_T,
        _native.METHOD_DF_RCCSD_T,
    )
)


def _atom_atomic_number(atom: typing.Any) -> int:
    if hasattr(atom, "atomic_number"):
        return int(atom.atomic_number)
    if isinstance(atom, tuple | list) and len(atom) >= 1:
        from .elements import atomic_number

        return int(atomic_number(atom[0]))
    raise TypeError(f"unsupported atom entry for frozen_core resolution: {atom!r}")


def _noble_gas_core_orbitals_for_atom(
    atomic_number: int, ecp_core_electrons: int = 0
) -> int:
    """Return standard noble-gas frozen-core spatial orbital count for one atom.

    Follows the periodic noble-gas shells:
      H-He (1-2): 0; Li-Ne (3-10): 1 (1s); Na-Ar (11-18): 5 (1s2s2p);
      K-Kr (19-36): 9 (Ar); Rb-Xe (37-54): 18 (Kr); Cs-Rn (55-86): 27 (Xe);
      Fr-Og (87-118): 43 (Rn).
    Any electrons already replaced by a scalar ECP are subtracted in pairs.
    """
    if atomic_number <= 2:
        total = 0
    elif atomic_number <= 10:
        total = 1
    elif atomic_number <= 18:
        total = 5
    elif atomic_number <= 36:
        total = 9
    elif atomic_number <= 54:
        total = 18
    elif atomic_number <= 86:
        total = 27
    elif atomic_number <= 118:
        total = 43
    else:
        raise ValueError(
            f"unsupported atomic number for automatic frozen_core: {atomic_number}"
        )
    ecp_pairs = max(0, int(ecp_core_electrons) // 2)
    return max(0, total - ecp_pairs)


def noble_gas_frozen_core_orbitals(
    atoms: typing.Sequence[typing.Any], basis: typing.Any = None
) -> int:
    """Compute the automatic noble-gas frozen-core spatial orbital count for a molecule."""
    by_element = getattr(basis, "by_element", None)
    total = 0
    for atom in atoms:
        z = _atom_atomic_number(atom)
        ecp_core = 0
        if by_element is not None and z in by_element:
            ecp_core = int(getattr(by_element[z], "ecp_core_electrons", 0))
        total += _noble_gas_core_orbitals_for_atom(z, ecp_core)
    return total


def normalize_frozen_core_option(
    frozen_core: int | bool | str | None, ccsd_frozen_core: int
) -> tuple[int, bool]:
    """Validate and normalize ``frozen_core`` / ``ccsd_frozen_core`` options.

    Returns ``(explicit_count, auto_noble_gas)``.
    """
    if (
        type(ccsd_frozen_core) is not int
        or ccsd_frozen_core < 0
        or ccsd_frozen_core >= 2**32
    ):
        raise ValueError("ccsd_frozen_core must be a non-negative uint32 integer")
    if frozen_core is not None and ccsd_frozen_core != 0:
        raise ValueError("specify either frozen_core or ccsd_frozen_core, not both")
    raw: typing.Any = ccsd_frozen_core if frozen_core is None else frozen_core
    if raw is False or (raw == 0 and type(raw) is int):
        return 0, False
    if raw is True:
        return 0, True
    if isinstance(raw, str):
        key = raw.strip().lower()
        if key in ("none", "all", "0"):
            return 0, False
        if key in ("auto", "noble_gas", "noble-gas", "valence"):
            return 0, True
        raise ValueError(
            "frozen_core string must be one of 'auto', 'noble_gas', 'valence', or 'none'"
        )
    if type(raw) is int:
        if raw < 0 or raw >= 2**32:
            raise ValueError("frozen_core must be a non-negative uint32 integer")
        return raw, False
    raise ValueError(
        "frozen_core must be a non-negative integer, bool, or 'auto'/'noble_gas'/'valence'/'none'"
    )


class _CalculatorNativeMixin:
    """Native descriptor, system construction, basis, and diagnostic helpers."""

    def _context_descriptor(self) -> _native.ContextDescriptor:
        return _native.ContextDescriptor(
            ctypes.sizeof(_native.ContextDescriptor),
            _native.ABI_VERSION,
            self._device_id,
            self._backend,
        )

    def _supports_fitted_ecp_basis(self) -> bool:
        """Allow creating an ECP system for a native fitted KS admission check."""
        # An ECP system describes only the orbital Hamiltonian. Delegate actual
        # fitted-ECP method, auxiliary-basis, and angular admission to the
        # single native source of truth in dft_method.cpp for strict-FP64 KS
        # calculations with an explicit ECP-free auxiliary basis.
        auxiliary_basis = getattr(self, "_auxiliary_basis", None)
        auxiliary_has_ecp = isinstance(auxiliary_basis, BasisSet) and any(
            element.ecp_core_electrons for element in auxiliary_basis.elements
        )
        explicit_ecp_free_aux = auxiliary_basis is not None and not auxiliary_has_ecp
        capabilities = getattr(self, "_capabilities", None)
        is_dft = (
            capabilities is not None and capabilities.family == "density_functional"
        )
        strict_ks_df_ecp = (
            is_dft
            and getattr(self, "_precision_mode", None) == _native.PRECISION_FP64
            and getattr(self, "_compiled_user_xc", None) is None
            and getattr(self, "_ks_options", None) is not None
            and explicit_ecp_free_aux
            and getattr(self, "_device_name", None) in ("cpu", "cuda")
        )
        return (
            (
                getattr(self, "_device_name", None) == "cpu"
                and is_dft
                and getattr(self, "_density_fitting_mode", None)
                == _native.DENSITY_FITTING_CPU_REFERENCE
            )
            or strict_ks_df_ecp
            or bool(getattr(self, "_composite_rks_second_order", False))
            or (
                bool(getattr(self, "_cuda_rks_second_order", False))
                and getattr(self, "_precision_mode", None) == _native.PRECISION_FP64
            )
        )

    def _method_descriptor(
        self,
        auxiliary_basis: ctypes.c_void_p | None = None,
        *,
        correlation_auxiliary_basis: ctypes.c_void_p | None = None,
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
            _native.CorrelationAuxiliaryMethodDescriptor
            if correlation_auxiliary_basis is not None
            else _native.CorrelationExecutionMethodDescriptor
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
        if self._method in _CORRELATED_METHODS:
            descriptor.ccsd_frozen_core = self._resolve_frozen_core(systems)
        from .initial_guess import (
            _uses_native_automatic_cpu,
            initial_guess_for_systems,
        )

        policy = initial_guess_for_systems(self, systems)
        if policy is not None:
            descriptor.initial_guess = ctypes.pointer(
                policy.native(automatic_cpu=_uses_native_automatic_cpu(self))
            )
        if correlation_auxiliary_basis is not None:
            descriptor.correlation_auxiliary_basis = correlation_auxiliary_basis
        if budget is not None:
            descriptor.application_energy_budget = budget.energy_abs
            descriptor.application_max_force_budget = budget.force_max_abs
            descriptor.application_rms_force_budget = budget.force_rms or 0.0
        if preconvergence is not None:
            descriptor.df_preconvergence = {"fp64": 1, "mixed": 2, "auto": 3}[
                preconvergence
            ]
        if (
            budget is not None
            or preconvergence is not None
            or correlation_auxiliary_basis is not None
        ):
            prefix = _native.MethodDescriptor.from_buffer(descriptor)
            prefix._extension_owner = descriptor
            return prefix
        return descriptor

    def _resolve_frozen_core(self, systems: typing.Any = None) -> int:
        if not getattr(self, "_frozen_core_auto", False):
            return int(getattr(self, "_ccsd_frozen_core", 0))
        if not systems:
            return 0
        counts = {
            noble_gas_frozen_core_orbitals(geom, getattr(self, "_basis", None))
            for geom in systems
        }
        if len(counts) > 1:
            raise ValueError(
                "automatic frozen_core requires all batch geometries to share one core orbital count"
            )
        return next(iter(counts))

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
        if (
            report is not None
            and self._device_name == "cuda"
            and self._ks_options is not None
        ):
            # The native aggregate certifies a complete stage census separately
            # from the physical total reported by the solve owner.
            complete = report.get("operator_work_counters_valid") is True
            for name in (
                "mixed_stage_fock_builds",
                "strict_stage_fock_builds",
                "post_scf_fock_builds",
            ):
                count = report.get(name)
                report[name] = count if complete and count != 2**64 - 1 else None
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
        consumer: str | None = None,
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
        selected_consumer = (
            consumer
            if consumer is not None
            else (
                self._auxiliary_basis_consumer(selected_operator, derivative_order)
                if auxiliary
                else self._full_df_basis_consumer(selected_operator, derivative_order)
            )
        )
        _calc_mod().require_basis(
            selected_basis,
            atoms,
            backend=self._density_fitting_backend() if auxiliary else self._device_name,
            operator=selected_operator,
            derivative_order=derivative_order,
            role="auxiliary" if auxiliary else "orbital",
            representation=selected_basis.representation
            if isinstance(selected_basis, BasisSet)
            else self._representation_name,
            consumer=selected_consumer,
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
            getattr(self, "_device_name", None) != "cuda"
            or getattr(self, "_auxiliary_basis", None) is None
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
        df_mode = getattr(self, "_density_fitting_mode", None)
        method = getattr(self, "_method", None)
        if (
            df_mode == _native.DENSITY_FITTING_FULL_CUDA
            and method in (_native.METHOD_MP2, _native.METHOD_DF_RCCSD_T)
            and derivative_order in (0, 1)
        ):
            return "full_df"
        if (
            df_mode == _native.DENSITY_FITTING_FULL_CUDA
            and method == _native.METHOD_UMP2
            and derivative_order == 0
            and self._is_spherical_all_electron_basis()
        ):
            return "full_df"
        if (
            df_mode in (_native.DENSITY_FITTING_CUDA, _native.DENSITY_FITTING_AUTO)
            and method == _native.METHOD_UHF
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
                **(
                    {
                        "correlation_auxiliary": identity(
                            self._correlation_auxiliary_basis
                        )
                    }
                    if getattr(self, "_correlation_auxiliary_basis", None) is not None
                    else {}
                ),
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
                        "frozen_core": (
                            "auto"
                            if getattr(self, "_frozen_core_auto", False)
                            else self._ccsd_frozen_core
                        ),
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
                        "ccsd_frozen_core": (
                            "auto"
                            if getattr(self, "_frozen_core_auto", False)
                            else self._ccsd_frozen_core
                        ),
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
        if self._method in (_native.METHOD_GFN1_XTB, _native.METHOD_GFN2_XTB):
            is_gfn1 = self._method == _native.METHOD_GFN1_XTB
            intrinsic = (
                {
                    "name": "GFN1-xTB intrinsic minimal basis",
                    "parameter_source": "tblite@fa8a4416e8fe093d0075bc10ac875494c2a449a9",
                    "element_domain": [1, 86],
                }
                if is_gfn1
                else {
                    "name": "GFN2-xTB intrinsic minimal basis",
                    "parameter_source": "xtbloom@5a67cc59ace94c8296e873503b2ae1298e7c2861",
                    "element_domain": [1, 86],
                }
            )
            return {
                "intrinsic_basis": intrinsic,
                "model_identity": canonical_hash(
                    {
                        "method": "gfn1-xtb" if is_gfn1 else "gfn2-xtb",
                        "intrinsic_basis": intrinsic,
                        "atoms": [a.atomic_number for a in atoms],
                        "charge": int(charge),
                        "multiplicity": int(multiplicity),
                    }
                ),
            }
        result = {}
        basis_roles: list[tuple[str, typing.Any]] = [
            ("orbital", self._basis),
            ("auxiliary", self._auxiliary_basis),
        ]
        if getattr(self, "_correlation_auxiliary_basis", None) is not None:
            basis_roles.append(
                ("correlation_auxiliary", self._correlation_auxiliary_basis)
            )
        for role, basis in basis_roles:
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
                role="auxiliary" if role == "correlation_auxiliary" else role,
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

    def _preflight_hf_basis(
        self, atoms: typing.Any, *, compute_forces: typing.Any = True
    ) -> None:
        """Reject the complete missing basis closure before native preparation.

        Keep dispersion admission independent of the Gaussian operator report.
        Runtime shape/resource and occupation checks remain native.
        """
        if self._method in (_native.METHOD_GFN1_XTB, _native.METHOD_GFN2_XTB):
            return
        if self._dispersion_method_ir is not None:
            self._dispersion_method_ir.preflight_atomic_numbers(
                tuple(atom.atomic_number for atom in atoms)
            )
        report = self.basis_capability_report(atoms, compute_forces=compute_forces)
        if not report["eligible"]:
            raise NotImplementedError("; ".join(report["reasons"]))

    def _attach_periodic_kpoints(
        self,
        context: ctypes.c_void_p,
        system: ctypes.c_void_p,
        kpoints: typing.Any,
    ) -> None:
        """Attach explicit fractional k-points and weights to a native periodic system."""
        if kpoints is None:
            return
        points = kpoints.kpoints_fractional
        if len(points) == 1 and all(abs(coord) <= 1e-12 for coord in points[0]):
            return
        set_kpoints = getattr(
            self._library, "generativeqc_system_set_periodic_kpoints_v1", None
        )
        if set_kpoints is None:
            raise NotImplementedError(
                "loaded native library does not support general periodic k-point sampling"
            )
        flat_kpoints = (ctypes.c_double * (3 * len(points)))(
            *(float(coord) for pt in points for coord in pt)
        )
        weights = (ctypes.c_double * len(kpoints.weights))(
            *(float(w) for w in kpoints.weights)
        )
        _native.check(
            self._library,
            set_kpoints(context, system, flat_kpoints, weights, len(points)),
            context=context,
        )

    def _attach_periodic_smearing(
        self,
        context: ctypes.c_void_p,
        system: ctypes.c_void_p,
        occupations: typing.Any,
    ) -> None:
        """Attach metallic occupation smearing parameters to a native periodic system."""
        if occupations is None or occupations.scheme == "fixed":
            return
        from .periodic import _KB_HARTREE_PER_KELVIN

        scheme_map = {
            "fermi_dirac": _native.PERIODIC_OCCUPATION_FERMI_DIRAC,
            "gaussian": _native.PERIODIC_OCCUPATION_GAUSSIAN,
            "methfessel_paxton": _native.PERIODIC_OCCUPATION_METHFESSEL_PAXTON,
        }
        scheme_id = scheme_map.get(occupations.scheme)
        if scheme_id is None:
            raise ValueError(f"unsupported occupation scheme {occupations.scheme!r}")
        width_eh = (
            float(occupations.smearing_width_eh)
            if occupations.smearing_width_eh is not None
            else float(occupations.electronic_temperature_k) * _KB_HARTREE_PER_KELVIN
        )
        set_smearing = getattr(
            self._library, "generativeqc_system_set_periodic_smearing_v1", None
        )
        if set_smearing is None:
            raise NotImplementedError(
                "loaded native library does not support periodic metallic occupation smearing"
            )
        _native.check(
            self._library,
            set_smearing(context, system, scheme_id, width_eh),
            context=context,
        )

    def _create_native_system(
        self,
        context: ctypes.c_void_p,
        atoms: Sequence[Atom],
        charge: int,
        multiplicity: int,
        basis: str | Sequence[Shell] | None = None,
        *,
        operator: str | None = None,
        derivative_order: int = 0,
        consumer: str | None = None,
        cell: typing.Any = None,
        kpoints: typing.Any = None,
        occupations: typing.Any = None,
    ) -> ctypes.c_void_p:
        if self._method in (_native.METHOD_GFN1_XTB, _native.METHOD_GFN2_XTB):
            if basis is not None:
                label = (
                    "GFN1-xTB"
                    if self._method == _native.METHOD_GFN1_XTB
                    else "GFN2-xTB"
                )
                raise ValueError(f"{label} does not accept a Gaussian basis")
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
            if cell is not None:
                create_periodic = getattr(
                    self._library, "generativeqc_system_create_periodic_v1", None
                )
                if create_periodic is None:
                    raise NotImplementedError(
                        "loaded native library does not support periodic Cell systems"
                    )
                flat_lattice = [float(entry) for row in cell.lattice for entry in row]
                periodic_descriptor = _native.PeriodicSystemDescriptorV1(
                    ctypes.sizeof(_native.PeriodicSystemDescriptorV1),
                    _native.ABI_VERSION,
                    ctypes.pointer(descriptor),
                    (ctypes.c_double * 9)(*flat_lattice),
                    (ctypes.c_uint8 * 3)(*(1 if flag else 0 for flag in cell.pbc)),
                    (ctypes.c_uint8 * 5)(0, 0, 0, 0, 0),
                )
                _native.check(
                    self._library,
                    create_periodic(
                        context,
                        ctypes.byref(periodic_descriptor),
                        ctypes.byref(system),
                    ),
                    context=context,
                )
                try:
                    self._attach_periodic_kpoints(context, system, kpoints)
                    self._attach_periodic_smearing(context, system, occupations)
                except BaseException:
                    self._library.generativeqc_system_destroy(system)
                    raise
            else:
                _native.check(
                    self._library,
                    self._library.generativeqc_system_create(
                        context, ctypes.byref(descriptor), ctypes.byref(system)
                    ),
                    context=context,
                )
            return system
        selected_basis = self._basis_for_atoms(
            atoms,
            basis,
            operator=operator,
            derivative_order=derivative_order,
            consumer=consumer,
        )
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
        if (
            cell is None
            and _basis_builtin.is_catalog_record(selected_basis, library=self._library)
            and (
                auxiliary_role is None
                or _basis_builtin.has_auxiliary_create(self._library)
            )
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
        use_template = cell is None and isinstance(selected_basis, BasisSet)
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
            core_array = (ctypes.c_int32 * len(cores))(*cores)
            term_array = (_native.EcpTermDescriptor * len(ecp_terms))(
                *(_native.EcpTermDescriptor(*t) for t in ecp_terms)
            )
            if cell is not None:
                create_periodic_ecp = getattr(
                    self._library, "generativeqc_system_create_periodic_ecp_v1", None
                )
                if create_periodic_ecp is None:
                    raise NotImplementedError(
                        "loaded native library does not support periodic ECP systems"
                    )
                create_periodic_ecp.argtypes = [
                    ctypes.c_void_p,
                    ctypes.POINTER(_native.PeriodicSystemDescriptorV1),
                    ctypes.POINTER(ctypes.c_int32),
                    ctypes.POINTER(_native.EcpTermDescriptor),
                    ctypes.c_size_t,
                    ctypes.POINTER(ctypes.c_void_p),
                ]
                create_periodic_ecp.restype = ctypes.c_int
                flat_lattice = [float(entry) for row in cell.lattice for entry in row]
                periodic_descriptor = _native.PeriodicSystemDescriptorV1(
                    ctypes.sizeof(_native.PeriodicSystemDescriptorV1),
                    _native.ABI_VERSION,
                    ctypes.pointer(descriptor),
                    (ctypes.c_double * 9)(*flat_lattice),
                    (ctypes.c_uint8 * 3)(*(1 if flag else 0 for flag in cell.pbc)),
                    (ctypes.c_uint8 * 5)(0, 0, 0, 0, 0),
                )
                _native.check(
                    self._library,
                    create_periodic_ecp(
                        context,
                        ctypes.byref(periodic_descriptor),
                        core_array,
                        term_array,
                        len(term_array),
                        ctypes.byref(system),
                    ),
                    context=context,
                )
                try:
                    self._attach_periodic_kpoints(context, system, kpoints)
                    self._attach_periodic_smearing(context, system, occupations)
                except BaseException:
                    self._library.generativeqc_system_destroy(system)
                    raise
                return system
            if (
                self._density_fitting_mode != _native.DENSITY_FITTING_NONE
                and not self._supports_fitted_ecp_basis()
                and self._method not in _CORRELATED_METHODS
            ):
                raise NotImplementedError(
                    "ECP density-fitting execution is not yet validated"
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
        if cell is not None:
            create_periodic = getattr(
                self._library, "generativeqc_system_create_periodic_v1", None
            )
            if create_periodic is None:
                raise NotImplementedError(
                    "loaded native library does not support periodic Cell systems"
                )
            flat_lattice = [float(entry) for row in cell.lattice for entry in row]
            periodic_descriptor = _native.PeriodicSystemDescriptorV1(
                ctypes.sizeof(_native.PeriodicSystemDescriptorV1),
                _native.ABI_VERSION,
                ctypes.pointer(descriptor),
                (ctypes.c_double * 9)(*flat_lattice),
                (ctypes.c_uint8 * 3)(*(1 if flag else 0 for flag in cell.pbc)),
                (ctypes.c_uint8 * 5)(0, 0, 0, 0, 0),
            )
            _native.check(
                self._library,
                create_periodic(
                    context,
                    ctypes.byref(periodic_descriptor),
                    ctypes.byref(system),
                ),
                context=context,
            )
            try:
                self._attach_periodic_kpoints(context, system, kpoints)
                self._attach_periodic_smearing(context, system, occupations)
            except BaseException:
                self._library.generativeqc_system_destroy(system)
                raise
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
