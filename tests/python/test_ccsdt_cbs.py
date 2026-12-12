"""Observable composition, failure, snapshot and lifetime contracts for CBS."""

from __future__ import annotations

import ctypes
import json
import math
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING

import numpy as np
import pytest
from generativeqc import CBSBasis, CCSDTCBSCalculator, Result
from generativeqc import cbs as cbs_module

if TYPE_CHECKING:
    from pathlib import Path
    from typing import Any

    from generativeqc import BasisSet


ATOMS = (("H", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 1.4)))


@pytest.mark.parametrize("device", ("cpu", "cuda"))
def test_cbs_rejects_external_budget_before_loading_execution(
    device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Never reinterpret a global cap as just correlation workspace."""
    from generativeqc import ResourceBudget

    def reject_runtime_load(**_options: object) -> None:
        pytest.fail("unsupported CBS budget initialized the runtime")

    def reject_catalog_query(*_args: object, **_options: object) -> None:
        pytest.fail("unsupported CBS budget selected a native basis catalog")

    monkeypatch.setattr(cbs_module._native, "load_library", reject_runtime_load)
    monkeypatch.setattr(cbs_module, "resolve_record", reject_catalog_query)
    inline_bases = (CBSBasis("sto-3g", 2), CBSBasis("def2-svp", 3))
    with pytest.raises(NotImplementedError, match="external ResourceBudget"):
        CCSDTCBSCalculator(
            inline_bases,
            device=device,
            calculator_options={"resource_budget": ResourceBudget(device_bytes=1024)},
        )


@pytest.mark.parametrize("failure", ("missing", "refused"))
def test_cbs_requires_native_plan_before_electronic_execution(
    bases: tuple[CBSBasis, CBSBasis],
    fake_native: list[dict],
    policy_library: ctypes.CDLL,
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    """Native admission cannot be replaced with Python extrapolation arithmetic."""

    def refuse(inputs: Any, output: Any) -> int:
        return cbs_module._native.STATUS_INVALID_ARGUMENT

    monkeypatch.setattr(
        policy_library,
        "generativeqc_cbs_extrapolation_query_v1",
        None if failure == "missing" else refuse,
    )
    monkeypatch.setattr(
        cbs_module._native, "load_library", lambda **options: policy_library
    )
    with pytest.raises((RuntimeError, ValueError), match="extrapolation"):
        CCSDTCBSCalculator(bases, device="cuda")
    assert fake_native == []


def test_cbs_requires_native_composition_before_electronic_execution(
    bases: tuple[CBSBasis, CBSBasis],
    fake_native: list[dict],
    policy_library: ctypes.CDLL,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An older library must not silently resume the Python composition path."""
    monkeypatch.setattr(policy_library, "generativeqc_cbs_compose_v1", None)
    monkeypatch.setattr(
        cbs_module._native, "load_library", lambda **options: policy_library
    )
    with pytest.raises(RuntimeError, match="native composition owner"):
        CCSDTCBSCalculator(bases, device="cuda")
    assert fake_native == []


@pytest.mark.parametrize("failure", ("missing", "refused"))
def test_cbs_requires_native_schedule_before_electronic_execution(
    bases: tuple[CBSBasis, CBSBasis],
    fake_native: list[dict],
    policy_library: ctypes.CDLL,
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    """An unavailable schedule owner cannot revive Python grouping rules."""

    def refuse(*arguments: Any) -> int:
        return cbs_module._native.STATUS_INVALID_ARGUMENT

    monkeypatch.setattr(
        policy_library,
        "generativeqc_cbs_schedule_query_v1",
        None if failure == "missing" else refuse,
    )
    monkeypatch.setattr(
        cbs_module._native, "load_library", lambda **options: policy_library
    )
    with pytest.raises(RuntimeError, match="schedule"):
        CCSDTCBSCalculator(bases, device="cuda")
    assert fake_native == []


@pytest.mark.parametrize("multiplicity", (1, 3))
def test_selected_native_plan_controls_composition_and_component_budgets(
    bases: tuple[CBSBasis, CBSBasis],
    fake_native: list[dict],
    policy_library: ctypes.CDLL,
    monkeypatch: pytest.MonkeyPatch,
    multiplicity: int,
) -> None:
    """A valid different receipt must flow through coefficients, E/F and budgets."""
    from generativeqc._cbs_plan import _Descriptor, native_cbs_plan

    expected = native_cbs_plan(policy_library, 2, 3, 4.0, 2.0, "exponential")
    query = policy_library.generativeqc_cbs_extrapolation_query_v1

    def selected_plan(inputs: Any, output: Any) -> int:
        copied = _Descriptor.from_buffer_copy(
            ctypes.string_at(inputs, ctypes.sizeof(_Descriptor))
        )
        copied.correlation_exponent = 4.0
        copied.hf_exponent = 2.0
        return query(ctypes.byref(copied), output)

    monkeypatch.setattr(
        policy_library, "generativeqc_cbs_extrapolation_query_v1", selected_plan
    )
    monkeypatch.setattr(
        cbs_module._native, "load_library", lambda **options: policy_library
    )
    workflow = CCSDTCBSCalculator(bases, device="cuda")
    assert workflow.hf_weights == expected.hf_weights
    assert workflow.mp2_weights == expected.mp2_weights
    result = workflow.singlepoint(ATOMS, multiplicity=multiplicity)
    assert {component.method for component in result.components} == (
        {"rhf", "mp2", "ccsd(t)"} if multiplicity == 1 else {"uhf", "ump2", "uccsd(t)"}
    )
    by_role = {
        role: component for component in result.components for role in component.roles
    }
    for role, coefficient in zip(
        ("hf_low", "hf_high", "mp2_low", "mp2_high", "correction_ccsdt"),
        (
            *expected.coefficients[:2],
            expected.coefficients[2] - 1,
            *expected.coefficients[3:5],
        ),
        strict=True,
    ):
        assert by_role[role].coefficient == pytest.approx(coefficient, abs=1e-15)
    assert result.energy == pytest.approx(
        math.fsum(
            component.coefficient * component.result.energy
            for component in result.components
        ),
        abs=1e-14,
    )
    np.testing.assert_allclose(
        result.forces,
        sum(
            component.coefficient * component.result.forces
            for component in result.components
        ),
        atol=1e-14,
    )
    amplification = math.fsum(
        abs(component.coefficient) for component in result.components
    )
    for event in fake_native:
        if multiplicity == 1:
            assert event["options"][
                "_correlation_convergence_budget"
            ].energy_abs == pytest.approx(1e-5 / amplification)
        else:
            assert "_correlation_convergence_budget" not in event["options"]


def test_full_df_groups_preserve_the_explicit_reference_model(
    bases: tuple[CBSBasis, CBSBasis], fake_native: list[dict]
) -> None:
    workflow = CCSDTCBSCalculator(
        bases,
        auxiliary_bases=("sto-3g", "def2-svp"),
        hf_reference="df",
        device="cuda",
    )
    result = workflow.singlepoint(ATOMS)
    assert result.basis_metadata["hf_reference"] == "df"
    assert len(fake_native) == len(result.execution_groups) == 2
    assert all(
        event["options"]["density_fitting"] == "full_cuda" for event in fake_native
    )
    assert all(event["closed"] for event in fake_native)


@pytest.mark.parametrize("reference", ("df", "guess", None))
def test_df_reference_requires_a_valid_model_and_auxiliaries(
    bases: tuple[CBSBasis, CBSBasis], reference: str | None
) -> None:
    with pytest.raises(ValueError):
        CCSDTCBSCalculator(bases, hf_reference=reference)


def test_df_cbs_same_reference_groups_and_force_weights(
    bases: tuple[CBSBasis, CBSBasis], fake_native: list[dict]
) -> None:
    workflow = CCSDTCBSCalculator(
        bases, device="cuda", auxiliary_bases=("sto-3g", "def2-svp")
    )
    result = workflow.singlepoint(ATOMS)
    assert len(fake_native) == len(result.execution_groups) == 2
    assert fake_native[0]["method"] == "df-ccsd(t)"
    assert fake_native[0]["options"]["density_fitting"] == "cuda"
    assert fake_native[1]["method"] == "mp2"
    assert fake_native[1]["options"]["density_fitting"] == "correlation_cuda"
    assert all(event["closed"] for event in fake_native)
    assert result.energy == pytest.approx(
        sum(
            component.coefficient * component.result.energy
            for component in result.components
        )
    )
    np.testing.assert_allclose(
        result.forces,
        sum(
            component.coefficient * component.result.forces
            for component in result.components
        ),
    )
    correction_mp2 = next(
        component
        for component in result.components
        if "correction_mp2" in component.roles
    )
    assert correction_mp2.roles == ("mp2_low", "correction_mp2")


@pytest.mark.parametrize(
    "options,error,match",
    (
        (
            {"device": "cuda", "auxiliary_bases": ("sto-3g",)},
            ValueError,
            "two explicit",
        ),
        (
            {
                "device": "cuda",
                "auxiliary_bases": ("sto-3g", "def2-svp"),
                "correction_auxiliary_basis": "def2-svp",
            },
            ValueError,
            "share their auxiliary",
        ),
        (
            {"device": "cuda", "correction_auxiliary_basis": "sto-3g"},
            ValueError,
            "requires auxiliary_bases",
        ),
    ),
)
def test_df_cbs_auxiliary_contract(
    bases: tuple[CBSBasis, CBSBasis], options: dict, error: type[Exception], match: str
) -> None:
    with pytest.raises(error, match=match):
        CCSDTCBSCalculator(bases, **options)


@pytest.fixture
def bases() -> tuple[CBSBasis, CBSBasis]:
    """Named bases here test orchestration, not a physical CBS basis sequence."""
    return CBSBasis("sto-3g", 2), CBSBasis("def2-svp", 3)


@pytest.fixture
def fake_native(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    """Inject detached receipts at the native execution boundary."""
    from generativeqc import _native
    from generativeqc._api_types import CcPerformanceResult
    from generativeqc._cbs_plan import (
        _METHOD_NAMES,
        NativeCbsComponentResult,
        NativeCbsComposer,
        NativeCbsExecution,
        NativeCbsGroupResult,
        native_cbs_schedule,
    )

    events = []
    policy_library = _native.load_library(device="cpu")
    unavailable = _native.STATUS_PRECISION_UNAVAILABLE
    methods = {name: method for method, name in _METHOD_NAMES.items()}
    library = SimpleNamespace(
        _handle=1,
        generativeqc_context_create=lambda *_: _native.STATUS_SUCCESS,
        generativeqc_system_destroy=lambda *_: None,
    )

    class FakeCalculator:
        _library = library

        def __init__(self, method: str, basis: BasisSet, **options: object) -> None:
            self.method = method
            self.basis = basis
            self.options = options
            self._correlation_preconvergence = options.get(
                "_correlation_preconvergence"
            )
            self.event = {"method": method, "basis": basis.identity, "closed": False}
            events.append(self.event)
            self._auxiliary_basis = options.get("auxiliary_basis")

        def _preflight_hf_basis(self, *_args: object, **_kwargs: object) -> None:
            pass

        def _context_descriptor(self) -> _native.ContextDescriptor:
            return _native.ContextDescriptor()

        def _create_native_system(
            self,
            context: object,
            atoms: tuple,
            charge: int,
            multiplicity: int,
            basis: BasisSet | None = None,
        ) -> tuple[tuple, int, int]:
            return atoms, charge, multiplicity

        def _method_descriptor(
            self, *_args: object, **_kwargs: object
        ) -> FakeCalculator:
            return self

        def basis_metadata(self, *_args: object, **_kwargs: object) -> dict:
            return {}

        def _accuracy_assessment(self, *_args: object, **_kwargs: object) -> None:
            return None

        def singlepoint(
            self, atoms: tuple, *, properties: tuple[str, ...], **kwargs: object
        ) -> Result:
            if self.method == "ccsd(t)" and kwargs.get("charge") == 2:
                raise RuntimeError("injected CC failure")
            basis_scale = 1.0 if self.basis.name == "sto-3g" else 2.0
            method_scale = {
                "rhf": 1.0,
                "uhf": 1.0,
                "mp2": 1.2,
                "ump2": 1.2,
                "ccsd(t)": 1.3,
                "uccsd(t)": 1.3,
                "df-ccsd(t)": 1.3,
            }[self.method]
            scale = basis_scale * method_scale
            coordinates = np.asarray([atom.position for atom in atoms])
            self.event["properties"] = properties
            self.event["options"] = self.options
            self.event["charge"] = kwargs.get("charge")
            self.event["multiplicity"] = kwargs.get("multiplicity")
            requested = self._correlation_preconvergence == "mixed" or (
                self._correlation_preconvergence == "auto"
                and "_correlation_convergence_budget" in self.options
            )
            # Model a valid optional-provider refusal: the request is copied,
            # no FP32 work executes, and the numerical owner still completes.
            performance = (
                CcPerformanceResult(
                    **{
                        name: 0
                        for name, _ in _native.CcPerformanceDiagnostic._fields_
                        if name not in ("struct_size", "abi_version")
                    },
                    ccsd_fp32_requested=requested,
                    ccsd_fp32_executed=False,
                    ccsd_fp32_refused=requested,
                    ccsd_fp32_gemm_calls=0,
                    lambda_fp32_requested=requested if "forces" in properties else None,
                    lambda_fp32_executed=False,
                    lambda_fp32_gemm_calls=0,
                )
                if self.method == "df-ccsd(t)"
                else None
            )
            return Result(
                energy=float(-scale + scale * np.sum(coordinates**2)),
                forces=-2.0 * scale * coordinates if "forces" in properties else None,
                converged=True,
                iterations=2,
                energy_change=1e-14,
                density_rms=1e-12,
                executed_backend="cuda"
                if self.options["device"] == "cuda"
                else "cpu_reference",
                cc_performance=performance,
            )

        def clear_cache(self) -> None:
            self.event["closed"] = True

        def singlepoint_components(
            self, atoms: tuple, *, companions: tuple[str, ...], **kwargs: object
        ) -> dict[str, Result]:
            primary = self.method
            results = {}
            try:
                for method in (primary, *companions):
                    self.method = method
                    results[method] = self.singlepoint(atoms, **kwargs)
            finally:
                self.method = primary
            return results

    def execute(
        _library: object,
        _context: object,
        plan: Any,
        identities: tuple[str, ...],
        inputs: tuple,
        *,
        force_atom_count: int,
        **schedule_options: bool,
    ) -> NativeCbsExecution:
        _, schedule = native_cbs_schedule(
            policy_library, plan, identities, **schedule_options
        )
        properties = ("energy", "forces") if force_atom_count else ("energy",)
        summaries = {}
        forces = {}
        diagnostics = []
        for slot, ((system, calculator), group) in enumerate(
            zip(inputs, schedule, strict=True)
        ):
            atoms, charge, multiplicity = system
            results = calculator.singlepoint_components(
                atoms,
                companions=tuple(
                    component.method for component in group.components[1:]
                ),
                properties=properties,
                charge=charge,
                multiplicity=multiplicity,
            )
            expected = (
                "cuda" if calculator.options["device"] == "cuda" else "cpu_reference"
            )
            for component in group.components:
                result = results[component.method]
                if not result.converged or result.executed_backend != expected:
                    raise RuntimeError(
                        "CBS component did not complete on the requested backend"
                    )
                if not math.isfinite(result.energy):
                    raise RuntimeError("CBS component returned a nonfinite energy")
                if force_atom_count and (
                    result.forces is None
                    or result.forces.shape != (force_atom_count, 3)
                    or not np.all(np.isfinite(result.forces))
                ):
                    raise RuntimeError("CBS component returned invalid analytic forces")
                for role in component.roles:
                    summaries[role] = NativeCbsComponentResult(
                        methods[component.method],
                        slot,
                        result.iterations,
                        _native.BACKEND_CUDA
                        if expected == "cuda"
                        else _native.BACKEND_CPU_REFERENCE,
                        result.energy,
                        result.energy_change,
                        result.density_rms,
                    )
                    forces[role] = result.forces
            diagnostics.append(
                NativeCbsGroupResult(
                    elapsed_seconds=1e-6,
                    primary_correlation=None,
                    mp2_companion=None,
                    cc_performance=results[calculator.method].cc_performance,
                    scf=None,
                    initial_guess=None,
                    precision=None,
                    precision_work=None,
                    precision_work_status=unavailable,
                    precision_work_events=(),
                    precision_work_operators=(),
                    incremental_direct_jk=None,
                    cc_precision_status=unavailable,
                    cc_precision=(),
                    df_response_status=unavailable,
                    df_response_counters=(),
                    df_response_seconds=(),
                    gradient_precision_status=unavailable,
                    gradient_precision=(),
                )
            )
        ordered = tuple(summaries[role] for role in range(6))
        role_forces = (
            tuple(forces[role] for role in range(6)) if force_atom_count else None
        )
        energy, composite_forces = NativeCbsComposer(policy_library, plan)(
            tuple(result.energy for result in ordered), role_forces
        )
        force_blocks = (
            np.stack((*composite_forces, *role_forces)) if force_atom_count else None
        )
        return NativeCbsExecution(energy, ordered, force_blocks, 0, tuple(diagnostics))

    monkeypatch.setattr(cbs_module, "native_cbs_execute", execute)
    monkeypatch.setattr(
        cbs_module,
        "cc_performance_result_from_diagnostic",
        lambda receipt, **_: receipt,
    )
    monkeypatch.setattr(cbs_module, "Calculator", FakeCalculator)
    return events


@pytest.mark.parametrize("hf_scheme", ("exponential", "highest"))
def test_complete_energy_and_force_use_same_weights(
    bases: tuple[CBSBasis, CBSBasis], fake_native: list[dict], hf_scheme: str
) -> None:
    workflow = CCSDTCBSCalculator(bases, device="cuda", hf_extrapolation=hf_scheme)
    result = workflow.singlepoint(iter(ATOMS))
    np.testing.assert_allclose(
        workflow.mp2_weights, (-8 / 19, 27 / 19), atol=1e-15, rtol=0
    )
    if hf_scheme == "exponential":
        ratio = math.exp(-1.63)
        np.testing.assert_allclose(
            workflow.hf_weights, (-ratio / (1 - ratio), 1 / (1 - ratio)), atol=1e-15
        )
    assert result.energy == pytest.approx(
        sum(
            component.coefficient * component.result.energy
            for component in result.components
        ),
        abs=1e-14,
    )
    np.testing.assert_allclose(
        result.forces,
        sum(
            component.coefficient * component.result.forces
            for component in result.components
        ),
        atol=1e-14,
        rtol=0,
    )
    assert result.energy == pytest.approx(
        result.hf_energy + result.mp2_correlation_energy + result.delta_ccsdt_energy
    )
    np.testing.assert_allclose(
        result.forces,
        result.hf_forces + result.mp2_correlation_forces + result.delta_ccsdt_forces,
    )
    assert result.executed_backend == "cuda" and result.converged
    assert len(result.components) == 5
    assert len(fake_native) == len(result.execution_groups) == 2
    assert all(event["closed"] for event in fake_native)
    reused = next(
        component
        for component in result.components
        if "correction_mp2" in component.roles
    )
    assert reused.roles == ("mp2_low", "correction_mp2")
    assert result.endpoint_seconds >= sum(
        group["elapsed_seconds"] for group in result.execution_groups
    )
    assert result.basis_metadata["frozen_core"] == 0


def test_explicit_third_correction_basis_and_energy_only(
    bases: tuple[CBSBasis, CBSBasis], fake_native: list[dict]
) -> None:
    result = CCSDTCBSCalculator(bases, correction_basis="def2-tzvp").singlepoint(
        ATOMS, properties=("energy",)
    )
    assert len(result.components) == 6
    assert (
        result.forces
        is result.hf_forces
        is result.mp2_correlation_forces
        is result.delta_ccsdt_forces
        is None
    )
    assert all(
        event["properties"] == ("energy",) and event["closed"] for event in fake_native
    )


def test_failure_releases_owner_and_next_geometry_can_complete(
    bases: tuple[CBSBasis, CBSBasis], fake_native: list[dict]
) -> None:
    workflow = CCSDTCBSCalculator(bases)
    with pytest.raises(RuntimeError, match="injected CC failure"):
        workflow.singlepoint(
            (("He", (0.0, 0.0, 0.0)), ("He", (0.0, 0.0, 1.4))), charge=2
        )
    assert all(event["closed"] for event in fake_native)
    assert workflow.singlepoint(ATOMS).converged


@pytest.mark.parametrize(
    "options",
    (
        {"density_fitting": "ri"},
        {"precision": "fp32"},
        {"method": "rhf"},
        {"unknown": True},
    ),
)
def test_inconsistent_hamiltonian_or_unknown_options_reject_before_native(
    bases: tuple[CBSBasis, CBSBasis], fake_native: list[dict], options: dict
) -> None:
    with pytest.raises(ValueError, match="unsupported CBS calculator options"):
        CCSDTCBSCalculator(bases, calculator_options=options)
    assert not fake_native


def test_cbs_frozen_core_option_validation_and_closed_shell_rejection(
    bases: tuple[CBSBasis, CBSBasis], fake_native: list[dict]
) -> None:
    with pytest.raises(ValueError, match="ccsd_frozen_core"):
        CCSDTCBSCalculator(bases, calculator_options={"ccsd_frozen_core": -1})
    with pytest.raises(ValueError, match="ccsd_frozen_core"):
        CCSDTCBSCalculator(bases, calculator_options={"ccsd_frozen_core": True})
    wf = CCSDTCBSCalculator(bases, calculator_options={"ccsd_frozen_core": 1})
    with pytest.raises(NotImplementedError, match="closed-shell CBS frozen-core"):
        wf.singlepoint(ATOMS, charge=0, multiplicity=1)
    assert not fake_native


@pytest.mark.parametrize(
    "parameter,value",
    (
        ("correlation_exponent", 0.0),
        ("correlation_exponent", float("nan")),
        ("hf_exponent", float("inf")),
        ("hf_exponent", True),
        ("hf_extrapolation", "fit-at-each-geometry"),
        ("device", "auto"),
        ("device_id", -1),
    ),
)
def test_invalid_configuration(
    bases: tuple[CBSBasis, CBSBasis], parameter: str, value: object
) -> None:
    with pytest.raises(ValueError):
        CCSDTCBSCalculator(bases, **{parameter: value})


def test_basis_contracts(bases: tuple[CBSBasis, CBSBasis]) -> None:
    with pytest.raises(ValueError, match="increasing"):
        CCSDTCBSCalculator(tuple(reversed(bases)))
    with pytest.raises(ValueError, match="distinct"):
        CCSDTCBSCalculator((bases[0], CBSBasis(bases[0].basis, 3)))
    with pytest.raises(ValueError, match="representation"):
        CCSDTCBSCalculator(
            bases, correction_basis=replace(bases[0].basis, representation="cartesian")
        )
    with pytest.raises(ValueError, match="cardinal"):
        CBSBasis("sto-3g", True)
    with pytest.raises(NotImplementedError, match="nuclear charges"):
        element = replace(bases[0].basis.elements[0], nuclear_charge=2)
        CBSBasis(replace(bases[0].basis, elements=(element,)), 2)


def test_cbs_binds_builtin_records_from_the_selected_catalog(
    policy_library: ctypes.CDLL, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Use complete selected-library records while preserving canonical identity."""
    from generativeqc import _basis_builtin, _model_resolution

    if (
        getattr(policy_library, "generativeqc_builtin_basis_record_query_v1", None)
        is None
    ):
        pytest.skip("requires the selected library's complete basis-record query")

    low = CBSBasis("STO_3G", 2)
    high = CBSBasis("DEF2_SVP", 3)
    expected_low = _basis_builtin.resolve_record(policy_library, "sto-3g", "spherical")
    alias_low = _basis_builtin.resolve_record(policy_library, "STO_3G", "spherical")
    expected_high = _basis_builtin.resolve_record(
        policy_library, "def2-svp", "spherical"
    )
    expected_correction = _basis_builtin.resolve_record(
        policy_library, "def2-tzvp", "spherical"
    )
    cartesian = _basis_builtin.resolve_record(policy_library, "STO_3G", "cartesian")
    expected_auxiliary_low = _basis_builtin.resolve_record(
        policy_library, "def2-svp", "spherical"
    )
    expected_auxiliary_high = _basis_builtin.resolve_record(
        policy_library, "def2-tzvp", "spherical"
    )
    assert expected_low.identity == alias_low.identity
    assert expected_low.identity != cartesian.identity

    def forbidden_portable(*_args: object, **_options: object) -> None:
        pytest.fail("selected CBS basis record reopened portable metadata")

    monkeypatch.setattr(
        cbs_module._native, "load_library", lambda **_options: policy_library
    )
    monkeypatch.setattr(cbs_module, "snapshot_basis", forbidden_portable)
    monkeypatch.setattr(_model_resolution, "_basis_pack", forbidden_portable)
    monkeypatch.setattr(_model_resolution, "_named_basis_record", forbidden_portable)
    workflow = CCSDTCBSCalculator(
        (low, high),
        correction_basis="DEF2_TZVP",
        auxiliary_bases=("DEF2_SVP", "DEF2_TZVP"),
        correction_auxiliary_basis="DEF2_TZVP",
        device="cuda",
    )

    assert workflow.mp2_bases[0].basis.identity == expected_low.identity
    assert workflow.mp2_bases[0].basis.name == "sto-3g"
    assert workflow.mp2_bases[1].basis.identity == expected_high.identity
    assert workflow.correction_basis.identity == expected_correction.identity
    assert (
        workflow._auxiliary_bases[expected_low.identity].identity
        == expected_auxiliary_low.identity
    )
    assert (
        workflow._auxiliary_bases[expected_high.identity].identity
        == expected_auxiliary_high.identity
    )
    assert (
        workflow._auxiliary_bases[expected_correction.identity].identity
        == expected_auxiliary_high.identity
    )


def test_cbs_selected_basis_refusal_and_identity_change_are_final(
    bases: tuple[CBSBasis, CBSBasis],
    policy_library: ctypes.CDLL,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Selected-catalog failures cannot be hidden by portable metadata fallback."""
    from generativeqc import _basis_builtin

    monkeypatch.setattr(
        cbs_module._native, "load_library", lambda **_options: policy_library
    )

    def forbidden_portable(*_args: object, **_options: object) -> None:
        pytest.fail("selected CBS basis refusal retried portable metadata")

    monkeypatch.setattr(cbs_module, "snapshot_basis", forbidden_portable)

    def reject_selected_basis(*_args: object, **_options: object) -> None:
        raise NotImplementedError("selected catalog refused the CBS basis")

    monkeypatch.setattr(cbs_module, "resolve_record", reject_selected_basis)
    with pytest.raises(NotImplementedError, match="selected catalog refused"):
        CCSDTCBSCalculator(bases)

    changed = replace(bases[0].basis, representation="cartesian")
    monkeypatch.setattr(
        cbs_module,
        "resolve_record",
        lambda _library, selector, _representation: (
            changed
            if selector == "sto-3g"
            else _basis_builtin.resolve_record(policy_library, selector, "spherical")
        ),
    )
    with pytest.raises(RuntimeError, match="changed its captured identity"):
        CCSDTCBSCalculator(bases)


def test_cbs_explicit_basis_and_json_keep_their_compatibility_path(
    policy_library: ctypes.CDLL,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Explicit records and canonical JSON are not built-in catalog selectors."""
    record = CBSBasis("sto-3g", 2).basis
    explicit = replace(
        record,
        provenance=replace(record.provenance, source="explicit CBS test record"),
    )
    path = tmp_path / "explicit-cbs-basis.json"
    explicit.write(path)
    legacy_library = SimpleNamespace(
        generativeqc_builtin_basis_resolve_name_v1=(
            policy_library.generativeqc_builtin_basis_resolve_name_v1
        ),
        generativeqc_bundled_basis_catalog_sha256=(
            policy_library.generativeqc_bundled_basis_catalog_sha256
        ),
    )
    with pytest.raises(
        RuntimeError, match="generativeqc_builtin_basis_record_query_v1"
    ):
        cbs_module._basis_snapshot("sto-3g", library=legacy_library)
    with pytest.raises(
        RuntimeError, match="generativeqc_builtin_basis_record_query_v1"
    ):
        CBSBasis("sto-3g", 2)._for_selected_library(legacy_library)
    with pytest.raises(
        RuntimeError, match="generativeqc_builtin_basis_resolve_name_v1"
    ):
        CBSBasis("sto-3g", 2)._for_selected_library(SimpleNamespace())

    def forbidden_catalog(*_args: object, **_options: object) -> None:
        pytest.fail("explicit CBS basis selected the built-in catalog")

    monkeypatch.setattr(cbs_module, "resolve_record", forbidden_catalog)
    assert cbs_module._basis_snapshot(explicit, library=policy_library) is explicit
    from_json = cbs_module._basis_snapshot(str(path), library=policy_library)
    assert from_json.identity == explicit.identity


@pytest.fixture
def ecp_model_bases(bases: tuple[CBSBasis, CBSBasis]) -> tuple[CBSBasis, CBSBasis]:
    """Synthetic scalar records exercise orchestration without a reference package."""
    potentials = [
        {
            "ecp_type": "scalar_ecp",
            "angular_momentum": [0],
            "r_exponents": [2],
            "gaussian_exponents": ["0.5"],
            "coefficients": [["0.2"]],
        }
    ]
    return tuple(
        CBSBasis(
            replace(
                item.basis,
                elements=(
                    replace(
                        item.basis.by_element[1],
                        atomic_number=11,
                        nuclear_charge=11,
                        ecp_core_electrons=10,
                        ecp_data=json.dumps(potentials, indent=item.cardinal),
                    ),
                ),
            ),
            item.cardinal,
        )
        for item in bases
    )


def test_ecp_hamiltonian_ignores_serialization_whitespace(
    ecp_model_bases: tuple[CBSBasis, CBSBasis], fake_native: list[dict]
) -> None:
    """One valence Hamiltonian survives snapshotting and every grouped endpoint."""
    low, high = ecp_model_bases
    unused = replace(
        high.basis.by_element[11],
        atomic_number=3,
        nuclear_charge=3,
        ecp_core_electrons=2,
    )
    high = CBSBasis(replace(high.basis, elements=(*high.basis.elements, unused)), 3)
    result = CCSDTCBSCalculator((low, high)).singlepoint(
        (("Na", (0, 0, 0)), ("Na", (0, 0, 3)))
    )
    assert result.basis_metadata["ecp_core_electrons"] == (10, 10)
    assert len(fake_native) == 2
    assert all(event["closed"] for event in fake_native)


@pytest.mark.parametrize("role", ("high", "correction"))
@pytest.mark.parametrize(
    "exponent,coefficient", (("0.50", "0.200"), ("5e-1", "2e-1"), (0.5, 0.2))
)
def test_ecp_hamiltonian_uses_native_numeric_parameters(
    ecp_model_bases: tuple[CBSBasis, CBSBasis],
    fake_native: list[dict],
    role: str,
    exponent: str | float,
    coefficient: str | float,
) -> None:
    """Equivalent BSE number encodings cannot change the native Hamiltonian."""
    low, high = ecp_model_bases
    element = high.basis.by_element[11]
    potentials = json.loads(element.ecp_data)
    potentials[0]["gaussian_exponents"][0] = exponent
    potentials[0]["coefficients"][0][0] = coefficient
    changed = replace(
        high.basis, elements=(replace(element, ecp_data=json.dumps(potentials)),)
    )
    workflow = (
        CCSDTCBSCalculator((low, CBSBasis(changed, 3)))
        if role == "high"
        else CCSDTCBSCalculator((low, high), correction_basis=changed)
    )
    result = workflow.singlepoint((("Na", (0, 0, 0)), ("Na", (0, 0, 3))))
    assert result.converged
    assert fake_native and all(event["closed"] for event in fake_native)


@pytest.mark.parametrize("role", ("high", "correction"))
@pytest.mark.parametrize("change", ("channels", "primitives", "duplicate"))
def test_ecp_hamiltonian_term_order_and_multiplicity(
    ecp_model_bases: tuple[CBSBasis, CBSBasis],
    fake_native: list[dict],
    role: str,
    change: str,
) -> None:
    """Term order is irrelevant, but repeated terms remain part of the operator."""
    low, high = ecp_model_bases
    potentials = [
        {
            "ecp_type": "scalar_ecp",
            "angular_momentum": [channel],
            "r_exponents": [2, 2],
            "gaussian_exponents": ["0.5", "0.8"],
            "coefficients": [["0.2", "0.3"]],
        }
        for channel in (0, 1)
    ]

    def with_potentials(item: CBSBasis, records: list[dict]) -> CBSBasis:
        element = item.basis.by_element[11]
        return CBSBasis(
            replace(
                item.basis,
                elements=(replace(element, ecp_data=json.dumps(records)),),
            ),
            item.cardinal,
        )

    low, high = (with_potentials(item, potentials) for item in (low, high))
    if change == "channels":
        potentials.reverse()
    elif change == "primitives":
        for potential in potentials:
            potential["r_exponents"].reverse()
            potential["gaussian_exponents"].reverse()
            potential["coefficients"][0].reverse()
    else:
        potential = potentials[0]
        potential["r_exponents"].append(potential["r_exponents"][0])
        potential["gaussian_exponents"].append(potential["gaussian_exponents"][0])
        potential["coefficients"][0].append(potential["coefficients"][0][0])
    changed = with_potentials(high, potentials)
    workflow = (
        CCSDTCBSCalculator((low, changed))
        if role == "high"
        else CCSDTCBSCalculator((low, high), correction_basis=changed.basis)
    )
    atoms = (("Na", (0, 0, 0)), ("Na", (0, 0, 3)))
    if change == "duplicate":
        with pytest.raises(ValueError, match="same ECP Hamiltonian"):
            workflow.singlepoint(atoms)
        assert not fake_native
    else:
        result = workflow.singlepoint(atoms)
        assert result.converged
        assert fake_native and all(event["closed"] for event in fake_native)


@pytest.mark.parametrize("change", ("potential", "core", "all-electron"))
@pytest.mark.parametrize("role", ("high", "correction"))
def test_cbs_rejects_inconsistent_ecp_hamiltonians(
    ecp_model_bases: tuple[CBSBasis, CBSBasis],
    fake_native: list[dict],
    change: str,
    role: str,
) -> None:
    """Basis extrapolation cannot hide a core-count or potential substitution."""
    low, high = ecp_model_bases
    element = high.basis.by_element[11]
    if change == "potential":
        potentials = json.loads(element.ecp_data)
        potentials[0]["coefficients"][0][0] = "0.3"
        element = replace(element, ecp_data=json.dumps(potentials))
    elif change == "core":
        element = replace(element, ecp_core_electrons=8)
    else:
        element = replace(element, ecp_core_electrons=0, ecp_data=None)
    changed = replace(high.basis, elements=(element,))
    workflow = (
        CCSDTCBSCalculator((low, CBSBasis(changed, 3)))
        if role == "high"
        else CCSDTCBSCalculator((low, high), correction_basis=changed)
    )
    with pytest.raises(ValueError, match="same ECP Hamiltonian"):
        workflow.singlepoint((("Na", (0, 0, 0)), ("Na", (0, 0, 3))))
    assert not fake_native


@pytest.mark.parametrize(
    "kwargs",
    (
        {"multiplicity": True},
        {"charge": True},
        {"properties": ()},
        {"properties": ("forces",)},
        {"properties": ("energy", "hessian")},
        {"properties": "energy"},
    ),
)
def test_invalid_execution_rejects_before_native(
    bases: tuple[CBSBasis, CBSBasis], fake_native: list[dict], kwargs: dict
) -> None:
    with pytest.raises((ValueError, TypeError, NotImplementedError)):
        CCSDTCBSCalculator(bases).singlepoint(ATOMS, **kwargs)
    assert not fake_native


@pytest.mark.parametrize("charge,multiplicity", ((1, 2), (0, 3)))
@pytest.mark.parametrize("hf_scheme", ("exponential", "highest"))
@pytest.mark.parametrize("correction", (None, "def2-svp", "def2-tzvp"))
def test_open_shell_composes_unrestricted_native_groups(
    bases: tuple[CBSBasis, CBSBasis],
    fake_native: list[dict],
    charge: int,
    multiplicity: int,
    hf_scheme: str,
    correction: str | None,
) -> None:
    """Spin selection preserves weights, grouping, charge and bounded ownership."""
    workflow = CCSDTCBSCalculator(
        bases, correction_basis=correction, hf_extrapolation=hf_scheme
    )
    result = workflow.singlepoint(
        iter(ATOMS), charge=charge, multiplicity=multiplicity, properties=("energy",)
    )
    assert {component.method for component in result.components} == {
        "uhf",
        "ump2",
        "uccsd(t)",
    }
    assert all(event["charge"] == charge for event in fake_native)
    assert all(event["multiplicity"] == multiplicity for event in fake_native)
    assert all(event["properties"] == ("energy",) for event in fake_native)
    assert all(event["closed"] for event in fake_native)
    assert len(result.execution_groups) == (3 if correction == "def2-tzvp" else 2)
    assert result.energy == pytest.approx(
        math.fsum(
            component.coefficient * component.result.energy
            for component in result.components
        )
    )
    assert result.energy == pytest.approx(
        result.hf_energy + result.mp2_correlation_energy + result.delta_ccsdt_energy
    )
    assert result.forces is result.hf_forces is None
    assert result.mp2_correlation_forces is result.delta_ccsdt_forces is None
    assert result.basis_metadata["spin_reference"] == "uhf"
    assert result.basis_metadata["charge"] == charge
    assert result.basis_metadata["multiplicity"] == multiplicity
    assert result.convergence["arithmetic"] == "fp64"
    assert result.convergence["selected"] == "strict_fp64"
    assert result.convergence["reason"] == "unrestricted_strict_convergence"
    assert result.convergence["scale"] == 0
    assert all(
        "_correlation_convergence_budget" not in event["options"]
        for event in fake_native
    )
    assert result.convergence["lambda_arithmetic"] == "not_requested"


@pytest.mark.parametrize("preconvergence", ("auto", "fp64", "mixed"))
def test_open_shell_df_uses_unrestricted_grouped_endpoints(
    bases: tuple[CBSBasis, CBSBasis],
    fake_native: list[dict],
    preconvergence: str,
) -> None:
    """DF changes only the selected operator, never the spin or grouping policy."""
    result = CCSDTCBSCalculator(
        bases,
        device="cuda",
        auxiliary_bases=("sto-3g", "def2-svp"),
        preconvergence=preconvergence,
    ).singlepoint(ATOMS, charge=1, multiplicity=2)
    assert result.converged
    assert {event["method"] for event in fake_native} == {"uccsd(t)", "ump2"}
    assert all(
        event["options"]["density_fitting"] == "correlation_cuda"
        for event in fake_native
    )
    assert all(
        "_correlation_preconvergence" not in event["options"] for event in fake_native
    )
    assert result.convergence["preconvergence"] == preconvergence
    assert result.convergence["preconvergence_selection"] == "fp64"
    assert result.convergence["arithmetic_request"] == "fp64"
    assert result.convergence["arithmetic"] == "fp64"


def test_open_shell_invalid_electron_state_rejects_before_native(
    bases: tuple[CBSBasis, CBSBasis], fake_native: list[dict]
) -> None:
    """An energy-only request still checks electron count and spin parity."""
    with pytest.raises(ValueError):
        CCSDTCBSCalculator(bases).singlepoint(
            ATOMS, multiplicity=2, properties=("energy",)
        )
    assert not fake_native


def test_one_workflow_can_alternate_closed_and_open_shell(
    bases: tuple[CBSBasis, CBSBasis], fake_native: list[dict]
) -> None:
    """Spin-specific method selection is per call, not mutable workflow state."""
    workflow = CCSDTCBSCalculator(bases)
    for multiplicity in (1, 3, 1):
        result = workflow.singlepoint(
            ATOMS, multiplicity=multiplicity, properties=("energy",)
        )
        assert result.basis_metadata["spin_reference"] == (
            "rhf" if multiplicity == 1 else "uhf"
        )
        assert result.convergence["selected"] == (
            "relaxed" if multiplicity == 1 else "strict_fp64"
        )
    assert all(event["closed"] for event in fake_native)


def test_open_shell_preserves_explicit_tighter_controls(
    bases: tuple[CBSBasis, CBSBasis], fake_native: list[dict]
) -> None:
    """Strict unrestricted admission is a ceiling, not a replacement for input."""
    controls = {
        "energy_tolerance": 1e-14,
        "density_tolerance": 1e-13,
        "ccsd_energy_tolerance": 1e-14,
        "ccsd_residual_tolerance": 1e-12,
    }
    result = CCSDTCBSCalculator(bases, calculator_options=controls).singlepoint(
        ATOMS, multiplicity=3, properties=("energy",)
    )
    for name, value in controls.items():
        assert result.convergence["limits"][name] == value
        assert all(event["options"][name] == value for event in fake_native)


def test_configuration_snapshots_caller_options(
    bases: tuple[CBSBasis, CBSBasis], fake_native: list[dict]
) -> None:
    options = {"energy_tolerance": 1e-12}
    workflow = CCSDTCBSCalculator(bases, calculator_options=options)
    options["method"] = "rhf"
    result = workflow.singlepoint(ATOMS)
    saved = result.forces.copy()
    result.components[0].result.forces.fill(99)
    np.testing.assert_array_equal(result.forces, saved)
    assert all(event["closed"] for event in fake_native)


@pytest.mark.parametrize(
    "change",
    (
        {"energy": float("nan")},
        {"forces": None},
        {"forces": np.zeros((1, 3))},
        {"forces": np.full((2, 3), float("inf"))},
        {"converged": False},
        {"executed_backend": "cpu_reference"},
    ),
)
def test_invalid_completed_component_never_publishes_and_closes_owner(
    bases: tuple[CBSBasis, CBSBasis],
    fake_native: list[dict],
    monkeypatch: pytest.MonkeyPatch,
    change: dict,
) -> None:
    original = cbs_module.Calculator.singlepoint

    def invalid(self: object, *args: object, **kwargs: object) -> Result:
        return replace(original(self, *args, **kwargs), **change)

    monkeypatch.setattr(cbs_module.Calculator, "singlepoint", invalid)
    with pytest.raises(RuntimeError, match="CBS"):
        CCSDTCBSCalculator(bases, device="cuda").singlepoint(ATOMS)
    assert all(event["closed"] for event in fake_native)


@pytest.mark.parametrize("correction", (None, "def2-svp", "def2-tzvp"))
@pytest.mark.parametrize("hf_scheme", ("exponential", "highest"))
@pytest.mark.parametrize("policy", ("standard", "fast"))
def test_routine_allocates_combined_component_budget(
    bases: tuple[CBSBasis, CBSBasis],
    fake_native: list[dict],
    correction: str | None,
    hf_scheme: str,
    policy: str,
) -> None:
    """Duplicate MP2 roles share one error; arbitrary weights must be bounded."""
    result = CCSDTCBSCalculator(
        bases,
        policy=policy,
        correction_basis=correction,
        hf_extrapolation=hf_scheme,
        correlation_exponent=2.5,
    ).singlepoint(ATOMS)
    assert len(result.execution_groups) == (3 if correction == "def2-tzvp" else 2)
    amplification = sum(abs(c.coefficient) for c in result.components)
    assert result.convergence["coefficient_l1"] == pytest.approx(amplification)
    assert result.convergence["selected"] == "relaxed"
    assert result.convergence["arithmetic"] == "fp64"
    for event in fake_native:
        options = event["options"]
        budget = options["_correlation_convergence_budget"]
        assert budget.energy_abs * amplification == pytest.approx(1e-5)
        assert budget.force_max_abs * amplification == pytest.approx(1e-4)
        assert budget.force_rms * amplification == pytest.approx(3e-5)
        assert options["ccsd_residual_tolerance"] > 1e-9
        assert options["precision"] == "fp64"
        assert event["closed"]


@pytest.mark.parametrize("policy", ("standard", "fast", "tight", "fp64"))
def test_preserves_tighter_explicit_controls(
    bases: tuple[CBSBasis, CBSBasis],
    fake_native: list[dict],
    policy: str,
) -> None:
    controls = {
        "energy_tolerance": 1e-13,
        "density_tolerance": 1e-12,
        "ccsd_energy_tolerance": 1e-13,
        "ccsd_residual_tolerance": 1e-11,
    }
    result = CCSDTCBSCalculator(
        bases, policy=policy, calculator_options=controls
    ).singlepoint(ATOMS)
    for name, value in controls.items():
        assert result.convergence["limits"][name] == value
        assert all(event["options"][name] == value for event in fake_native)


@pytest.mark.parametrize("profile", ("standard", "fast"))
def test_explicit_tight_budget_retains_strict_controls(
    bases: tuple[CBSBasis, CBSBasis],
    fake_native: list[dict],
    profile: str,
) -> None:
    from generativeqc import PrecisionPolicy, TargetErrorBudget

    policy = PrecisionPolicy(profile, budget=TargetErrorBudget(1e-12, 1e-11))
    result = CCSDTCBSCalculator(bases, policy=policy).singlepoint(ATOMS)
    assert result.convergence["selected"] == "strict_fp64"
    assert result.convergence["reason"] == "component_budget_requires_strict"
    assert all(
        "_correlation_convergence_budget" not in event["options"]
        for event in fake_native
    )
    assert all(
        event["options"]["ccsd_residual_tolerance"] == 1e-10 for event in fake_native
    )


@pytest.mark.parametrize("policy", ("balanced", "strict", "audit_auto"))
def test_cbs_rejects_unimplemented_policy_audits(
    bases: tuple[CBSBasis, CBSBasis], policy: str
) -> None:
    with pytest.raises(NotImplementedError, match="without target audits"):
        CCSDTCBSCalculator(bases, policy=policy)


def test_convergence_metadata_is_detached(
    bases: tuple[CBSBasis, CBSBasis], fake_native: list[dict]
) -> None:
    workflow = CCSDTCBSCalculator(bases, policy="fast")
    first = workflow.singlepoint(ATOMS)
    first.convergence["limits"].clear()
    first.convergence["budget"].clear()
    second = workflow.singlepoint(ATOMS)
    assert second.convergence["limits"]["ccsd_residual_tolerance"] > 1e-9
    assert second.convergence["budget"]["energy_abs"] == 1e-5


@pytest.mark.parametrize("policy", ("standard", "fast", "tight"))
def test_explicit_fp64_preserves_independent_convergence(
    bases: tuple[CBSBasis, CBSBasis],
    fake_native: list[dict],
    monkeypatch: pytest.MonkeyPatch,
    policy: str,
) -> None:
    """Execution can be all-FP64 even when a scientific allowance is present."""
    original = cbs_module.Calculator.__init__

    def with_transport(self: object, *args: object, **kwargs: object) -> None:
        original(self, *args, **kwargs)
        self._correlation_preconvergence = kwargs.get("_correlation_preconvergence")

    monkeypatch.setattr(cbs_module.Calculator, "__init__", with_transport)
    result = CCSDTCBSCalculator(
        bases,
        auxiliary_bases=("sto-3g", "def2-svp"),
        device="cuda",
        policy=policy,
        preconvergence="fp64",
    ).singlepoint(ATOMS)
    assert result.convergence["selected"] == (
        "strict_fp64" if policy == "tight" else "relaxed"
    )
    assert result.convergence["arithmetic_request"] == "fp64"
    assert result.convergence["lambda_arithmetic_request"] == "fp64"
    assert result.convergence["arithmetic"] == "fp64"
    assert (result.convergence["scale"] > 0) is (policy != "tight")
    assert fake_native[0]["options"]["_correlation_preconvergence"] == "fp64"
    assert "_correlation_preconvergence" not in fake_native[1]["options"]


@pytest.mark.parametrize(
    "options,error,match",
    (
        ({"preconvergence": "unknown"}, ValueError, "preconvergence"),
        ({"preconvergence": "mixed"}, NotImplementedError, "DF bases"),
        ({"policy": "fp64", "preconvergence": "mixed"}, ValueError, "fp64 policy"),
    ),
)
def test_cbs_preconvergence_validation(
    bases: tuple[CBSBasis, CBSBasis],
    options: dict,
    error: type[Exception],
    match: str,
) -> None:
    with pytest.raises(error, match=match):
        CCSDTCBSCalculator(bases, **options)


@pytest.mark.parametrize("executed", (True, False))
@pytest.mark.parametrize("policy", ("standard", "fast", "tight"))
@pytest.mark.parametrize("lambda_executed", (True, False, None))
@pytest.mark.parametrize("forces", (True, False))
def test_mixed_reports_executed_arithmetic_and_resource_fallback(
    bases: tuple[CBSBasis, CBSBasis],
    fake_native: list[dict],
    monkeypatch: pytest.MonkeyPatch,
    executed: bool,
    lambda_executed: bool | None,
    forces: bool,
    policy: str,
) -> None:
    """A refused FP32 request must remain an observable FP64 result."""
    from generativeqc import _native
    from generativeqc._api_types import CcPerformanceResult

    performance = CcPerformanceResult(
        **{
            name: 0
            for name, _ in _native.CcPerformanceDiagnostic._fields_
            if name not in ("struct_size", "abi_version")
        },
        ccsd_fp32_requested=True,
        ccsd_fp32_executed=executed,
        ccsd_fp32_refused=not executed,
        ccsd_fp32_evaluations=2 if executed else 0,
        ccsd_fp32_gemm_calls=12 if executed else 0,
        ccsd_fp32_cast_elements=100 if executed else 0,
        lambda_fp32_requested=None if lambda_executed is None else True,
        lambda_fp32_executed=lambda_executed,
        lambda_fp32_refused=not lambda_executed,
        lambda_fp32_gemm_calls=20 if lambda_executed else 0,
    )
    original = cbs_module.Calculator.singlepoint
    original_init = cbs_module.Calculator.__init__

    def with_transport(self: object, *args: object, **kwargs: object) -> None:
        original_init(self, *args, **kwargs)
        self._correlation_preconvergence = kwargs.get("_correlation_preconvergence")

    def measured(self: object, *args: object, **kwargs: object) -> Result:
        return replace(original(self, *args, **kwargs), cc_performance=performance)

    monkeypatch.setattr(cbs_module.Calculator, "singlepoint", measured)
    monkeypatch.setattr(cbs_module.Calculator, "__init__", with_transport)
    owner = CCSDTCBSCalculator(
        bases,
        auxiliary_bases=("sto-3g", "def2-svp"),
        device="cuda",
        policy=policy,
        preconvergence="mixed",
    )
    properties = ("energy", "forces") if forces else ("energy",)
    if forces and lambda_executed is None:
        with pytest.raises(RuntimeError, match="Lambda FP32 admission telemetry"):
            owner.singlepoint(ATOMS, properties=properties)
    else:
        result = owner.singlepoint(ATOMS, properties=properties)
        assert result.convergence["selected"] == (
            "strict" if policy == "tight" else "relaxed"
        )
        if policy == "tight":
            assert result.convergence["budget"] is None
            assert result.convergence["limits"]["ccsd_residual_tolerance"] == 1e-10
            assert all(
                "_correlation_convergence_budget" not in event["options"]
                for event in fake_native
            )
        assert result.convergence["arithmetic_request"] == "df_ccsd_fp32_preconvergence"
        assert result.convergence["arithmetic"] == (
            "mixed" if executed or (forces and lambda_executed) else "fp64"
        )
        assert result.convergence["lambda_arithmetic_request"] == (
            "df_lambda_fp32_preconvergence" if forces else "not_requested"
        )
        assert result.convergence["lambda_arithmetic"] == (
            "not_requested" if not forces else "mixed" if lambda_executed else "fp64"
        )
    assert all(event["closed"] for event in fake_native)


@pytest.mark.parametrize("policy", ("standard", "fast"))
def test_routine_missing_precision_telemetry_cannot_publish(
    bases: tuple[CBSBasis, CBSBasis],
    fake_native: list[dict],
    monkeypatch: pytest.MonkeyPatch,
    policy: str,
) -> None:
    original = cbs_module.Calculator.singlepoint

    def unmeasured(self: object, *args: object, **kwargs: object) -> Result:
        return replace(original(self, *args, **kwargs), cc_performance=None)

    monkeypatch.setattr(cbs_module.Calculator, "singlepoint", unmeasured)
    with pytest.raises(RuntimeError, match="FP32 admission telemetry"):
        CCSDTCBSCalculator(
            bases, auxiliary_bases=("sto-3g", "def2-svp"), device="cuda", policy=policy
        ).singlepoint(ATOMS)
    assert all(event["closed"] for event in fake_native)


def test_default_is_routine_and_tight_preserves_legacy_limits(
    bases: tuple[CBSBasis, CBSBasis],
    fake_native: list[dict],
) -> None:
    """Default promotion and the explicit strict escape are observable contracts."""
    default = CCSDTCBSCalculator(bases).singlepoint(ATOMS)
    fast = CCSDTCBSCalculator(bases, policy="fast").singlepoint(ATOMS)
    tight = CCSDTCBSCalculator(bases, policy="Tight").singlepoint(ATOMS)
    fp64 = CCSDTCBSCalculator(bases, policy="fp64").singlepoint(ATOMS)
    assert default.convergence["requested_policy"] == "standard"
    assert default.convergence["limits"] == fast.convergence["limits"]
    assert default.convergence["budget"] == fast.convergence["budget"]
    assert default.convergence["limits"]["ccsd_energy_tolerance"] == 1e-8
    assert default.convergence["limits"]["density_tolerance"] == 1e-11
    assert default.convergence["limits"]["ccsd_residual_tolerance"] == 1e-7
    assert tight.convergence["limits"] == fp64.convergence["limits"]
    assert tight.convergence["limits"]["ccsd_energy_tolerance"] == 1e-12
    assert tight.convergence["limits"]["ccsd_residual_tolerance"] == 1e-10
    assert tight.convergence["budget"] is None
