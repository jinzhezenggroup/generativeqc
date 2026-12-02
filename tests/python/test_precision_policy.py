"""Application budgets must gate actual observables and bound fallback work."""

import ctypes
import json
import typing
from dataclasses import FrozenInstanceError, fields, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from generativeqc import (
    Calculator,
    GridSpec,
    KsOptions,
    MethodCapabilities,
    ObservableTarget,
    PrecisionBudgetError,
    PrecisionCalculator,
    PrecisionPolicy,
    ResolvedModel,
    Result,
    TargetAccuracy,
    TargetErrorBudget,
    _native,
)
from generativeqc import precision_policy as implementation
from generativeqc.batch import BatchItemResult

from tools.generativeqc_validation.native_registry_stub import (
    install_registry_stub,
    install_scf_defaults_stub,
)

ATOMS = (("H", (0, 0, -0.7)), ("H", (0, 0, 0.7)))
ENERGY = TargetAccuracy((ObservableTarget("energy", "absolute", "Eh", absolute=1e-6),))


def result(energy: float = -1.0, force: float = 0.0, **changes: typing.Any) -> Result:
    """A converged endpoint whose arrays are independent of native ownership."""
    forces = np.zeros((2, 3))
    forces[0, 0] = force
    return replace(
        Result(energy, forces, True, 4, 1e-12, 1e-10, "cpu_reference"), **changes
    )


def policy_metadata(library: typing.Any, **capabilities: typing.Any) -> SimpleNamespace:
    """Borrow native predicates without granting the fake backend real work."""
    return SimpleNamespace(
        generativeqc_precision_controls_query_v1=library.generativeqc_precision_controls_query_v1,
        generativeqc_precision_admission_query_v1=library.generativeqc_precision_admission_query_v1,
        generativeqc_scf_defaults_query_v1=library.generativeqc_scf_defaults_query_v1,
        generativeqc_precision_execution_run_v1=library.generativeqc_precision_execution_run_v1,
        generativeqc_observable_comparison_query_v1=library.generativeqc_observable_comparison_query_v1,
        generativeqc_precision_candidate_query_v1=library.generativeqc_precision_candidate_query_v1,
        generativeqc_internal_precision_facade_controls_query_v1=(
            library.generativeqc_internal_precision_facade_controls_query_v1
        ),
        generativeqc_internal_precision_facade_route_query_v1=(
            library.generativeqc_internal_precision_facade_route_query_v1
        ),
        **capabilities,
    )


@pytest.fixture
def backend(
    monkeypatch: pytest.MonkeyPatch, policy_library: typing.Any
) -> SimpleNamespace:
    """Inject endpoint observations while exercising the real policy controller.

    Native numerical/model qualification lives in the companion integration
    tests. This backend checks owner lifetimes and supplies failure conditions
    that are hard to produce reproducibly with a converged molecular solve.
    """
    state = SimpleNamespace(
        outputs=[],
        instances=[],
        calls=[],
        live=None,
        block_auto=False,
        auto_properties=None,
        transport_v2=False,
        fock_precision=False,
        standard_convergence=False,
        missing_admission=False,
        missing_execution=False,
        missing_observable=False,
        missing_candidate=False,
    )

    class Backend:
        def __init__(self, **options: typing.Any) -> None:
            selector = options.pop("_execution_selector", None)
            options.pop("_selected_library", None)
            if state.block_auto and options["precision"] == "auto":
                raise NotImplementedError("unavailable AUTO domain")
            self.options = options
            self._device_name = options.get("device", "cpu")
            self._method = _native.METHOD_RHF
            self._library = policy_metadata(policy_library)
            if state.missing_admission:
                self._library.generativeqc_precision_admission_query_v1 = None
            if state.missing_execution:
                self._library.generativeqc_precision_execution_run_v1 = None
            if state.missing_observable:
                self._library.generativeqc_observable_comparison_query_v1 = None
            if state.missing_candidate:
                self._library.generativeqc_precision_candidate_query_v1 = None
            if state.standard_convergence:
                self._device_name = options.get("device")
                install_scf_defaults_stub(
                    self._library, (1e-9, 1e-5, 1e-12), qualified=True
                )
            self._basis = options.get("basis", ())
            self._auxiliary_basis = options.get("auxiliary_basis")
            self._ks_options = options.get("ks_options")
            self._application_precision_budget = options.get(
                "_application_precision_budget"
            )
            if state.transport_v2:
                self._library.generativeqc_application_precision_version_v2 = lambda: 2
            if state.fock_precision:
                self._library.generativeqc_application_fock_precision_version_v2 = (
                    lambda: 2
                )
            if options.get("method") == "pbe0-rks" and self._ks_options is None:
                from generativeqc import KsOptions

                self._ks_options = KsOptions()
            if self._ks_options is not None:
                from generativeqc.ks import resolve_ks_options

                self._ks_options = resolve_ks_options(
                    options["method"], self._ks_options
                )
            self._density_fitting_mode = 0
            self._density_fitting_relative_threshold = 1e-10
            self._energy_tolerance = options.get("energy_tolerance", 1e-10)
            self._density_tolerance = options.get("density_tolerance", 1e-8)
            self._screening_tolerance = options.get("screening_tolerance", 1e-12)
            self.capabilities = MethodCapabilities(
                "rhf",
                "hartree_fock",
                True,
                True,
                frozenset(("energy", "forces")),
                frozenset(("hessian",)),
            )
            if options["precision"] == "auto" and state.auto_properties is not None:
                self.capabilities = replace(
                    self.capabilities, supported_properties=state.auto_properties
                )
            state.instances.append(self)
            if selector is not None:

                def configure(
                    precision: str,
                    controls: dict,
                    budget: typing.Any = None,
                    *,
                    legacy_ks_transport: bool = False,
                ) -> None:
                    """Inject admission outcomes, not a second model resolver."""
                    if precision == "auto" and state.block_auto:
                        raise NotImplementedError("unavailable AUTO domain")
                    self.options = {**self.options, "precision": precision, **controls}
                    self._application_precision_budget = budget
                    if legacy_ks_transport:
                        original = self._ks_options
                        self._ks_options = replace(
                            original,
                            _precision_budget=(
                                budget.energy_abs,
                                budget.force_max_abs,
                                budget.force_rms or 0.0,
                            ),
                        )
                        object.__setattr__(
                            self._ks_options, "_method_ir", original._method_ir
                        )
                        self._application_precision_budget = None
                    for name, value in controls.items():
                        setattr(self, "_" + name, value)
                    if precision == "auto" and state.auto_properties is not None:
                        self.capabilities = replace(
                            self.capabilities,
                            supported_properties=state.auto_properties,
                        )

                selector(self, configure)

        def basis_metadata(self, *args: typing.Any, **kwargs: typing.Any) -> dict:
            return {"orbital": {"mathematical_identity": "orbital"}}

        def _effective_ks_options(
            self, *args: typing.Any, **kwargs: typing.Any
        ) -> None:
            return None

        def resolved_model(
            self, *args: typing.Any, **kwargs: typing.Any
        ) -> ResolvedModel:
            return ResolvedModel("rhf", "geometry", "orbital", 2)

        def singlepoint(self, atoms: typing.Any, **options: typing.Any) -> Result:
            assert state.live is None or state.live is self, (
                "another endpoint retained its workspace"
            )
            state.live = self
            state.calls.append((self, atoms, options))
            output = state.outputs.pop(0)
            if isinstance(output, BaseException):
                raise output
            return output

        def clear_cache(self) -> None:
            if state.live is self:
                state.live = None

    monkeypatch.setattr(implementation, "Calculator", Backend)
    monkeypatch.setattr("generativeqc.ecp.resolve_ecp", lambda *args: ((0, 0), ()))
    return state


def test_fast_rejects_missing_policy_before_molecular_work(
    backend: SimpleNamespace,
) -> None:
    """An older installation cannot turn missing admission into an FP64 audit."""
    backend.missing_admission = True
    with pytest.raises(NotImplementedError, match="required precision-admission query"):
        PrecisionCalculator(policy="fast")
    assert backend.calls == []


@pytest.mark.parametrize(
    "profile", ("standard", "fp64", "balanced", "strict", "audit_auto", "fast")
)
def test_all_profiles_require_native_execution_before_molecular_work(
    backend: SimpleNamespace, profile: str
) -> None:
    backend.missing_execution = True
    with pytest.raises(
        NotImplementedError, match="required precision execution controller"
    ):
        PrecisionCalculator(policy=profile)
    assert backend.calls == []


@pytest.mark.parametrize(
    "profile", ("standard", "fp64", "balanced", "strict", "audit_auto", "fast")
)
def test_all_profiles_require_native_observables_before_molecular_work(
    backend: SimpleNamespace, profile: str
) -> None:
    backend.missing_observable = True
    with pytest.raises(NotImplementedError, match="required observable comparison"):
        PrecisionCalculator(policy=profile)
    assert backend.calls == []


@pytest.mark.parametrize(
    "profile", ("standard", "fp64", "balanced", "strict", "audit_auto", "fast")
)
def test_all_profiles_require_native_classification_before_molecular_work(
    backend: SimpleNamespace, profile: str
) -> None:
    backend.missing_candidate = True
    with pytest.raises(NotImplementedError, match="required precision-candidate query"):
        PrecisionCalculator(policy=profile)
    assert backend.calls == []


def test_missing_selected_candidate_protocol_does_not_start_electronic_work(
    backend: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    calculator = PrecisionCalculator(policy="balanced")
    monkeypatch.setattr(
        calculator._candidate._library,
        "generativeqc_precision_candidate_query_v1",
        None,
    )
    with pytest.raises(NotImplementedError, match="required precision-candidate query"):
        calculator.singlepoint(ATOMS)
    assert backend.calls == []


def test_missing_selected_observable_protocol_does_not_start_a_candidate(
    backend: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    calculator = PrecisionCalculator(policy="balanced")
    monkeypatch.setattr(
        calculator._candidate._library,
        "generativeqc_observable_comparison_query_v1",
        None,
    )
    with pytest.raises(NotImplementedError, match="required observable comparison"):
        calculator.singlepoint(ATOMS)
    assert backend.calls == []


def test_native_measurements_control_the_observable_rejection(
    backend: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    from generativeqc._observable_comparison import _Comparison, _Context

    backend.outputs = [result(), result(), result()]
    calculator = PrecisionCalculator(policy="balanced")

    def rejected(
        context: typing.Any,
        forces: typing.Any,
        reference: typing.Any,
        output: typing.Any,
    ) -> int:
        descriptor = ctypes.cast(context, ctypes.POINTER(_Context)).contents
        result = ctypes.cast(output, ctypes.POINTER(_Comparison)).contents
        result.policy_version, result.measured_mask, result.met_mask = (
            1,
            descriptor.requested_mask,
            0,
        )
        for slot in range(3):
            if descriptor.requested_mask & (1 << slot):
                (
                    result.differences[slot],
                    result.reference_norms[slot],
                    result.allowances[slot],
                ) = 1, 0, 0.5
        return 0

    monkeypatch.setattr(
        calculator._candidate._library,
        "generativeqc_observable_comparison_query_v1",
        rejected,
    )
    with pytest.raises(PrecisionBudgetError) as failure:
        calculator.singlepoint(ATOMS)
    assert failure.value.validation.status == "observed_unmet"
    assert failure.value.validation.solve_count == 3
    assert all(
        error.difference == 1 and error.allowance == 0.5
        for error in failure.value.validation.errors
    )


def test_selected_execution_refusal_does_not_start_a_portable_candidate(
    backend: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    calculator = PrecisionCalculator(policy="balanced")
    selected = calculator._candidate._library
    monkeypatch.setattr(
        selected,
        "generativeqc_precision_execution_run_v1",
        lambda *args: _native.STATUS_INVALID_ARGUMENT,
    )
    selected.generativeqc_status_message = lambda status: b"selected controller refused"
    with pytest.raises(RuntimeError, match="selected controller refused"):
        calculator.singlepoint(ATOMS)
    assert backend.calls == []


@pytest.mark.parametrize("profile", ["audit_auto", "balanced", "strict", "Balanced"])
def test_presets_are_immutable_allowances(profile: str) -> None:
    policy = PrecisionPolicy(profile)
    assert policy.profile == profile.lower()
    assert {item.observable for item in policy.target.observables} == {
        "energy",
        "forces",
    }
    assert TargetAccuracy.from_dict(policy.to_dict()["target"]) == policy.target
    with pytest.raises(FrozenInstanceError):
        policy.profile = "audit_auto"


@pytest.mark.parametrize(
    "profile", ["standard", "Standard", "STANDARD", "fp64", "FP64", "Fp64"]
)
def test_standard_executes_once_without_inventing_budget_evidence(
    backend: SimpleNamespace, profile: str
) -> None:
    """Single strict execution is distinct from a measured observable agreement."""
    native = result()
    backend.outputs = [native]
    calculator = PrecisionCalculator(policy=profile)
    output = calculator.singlepoint(ATOMS)
    report = output.precision_validation
    assert len(backend.calls) == len(backend.instances) == report.solve_count == 1
    assert report.status == "strict_fp64"
    assert report.target is None and report.errors == report.rejected_errors == ()
    assert "no-observable-audit" in report.reference
    assert report.solves[0].requested_precision == "fp64"
    assert backend.live is calculator._candidate
    calculator.clear_cache()
    assert backend.live is None
    assert calculator.policy.to_dict() == {"profile": profile.lower(), "target": None}
    assert json.loads(json.dumps(report.to_dict(), allow_nan=False))["target"] is None
    np.testing.assert_array_equal(output.forces, native.forces)


@pytest.mark.parametrize("mode", ("direct", "df"))
@pytest.mark.parametrize(
    "method", ("hf", "pbe", "pbe0", "b3lyp", "r2scan", "r2scan-3c", "m06-2x", "wb97m-v")
)
@pytest.mark.parametrize("explicit_policy", (False, True))
def test_public_defaults_match_readme_standard_endpoint(
    backend: SimpleNamespace,
    tmp_path: Path,
    mode: str,
    method: str,
    explicit_policy: bool,
) -> None:
    """Omitted controls must select the measured endpoint, not an extra audit."""
    from benchmarks.readme_defaults import METHODS, native_calculator

    backend.standard_convergence = True
    options: dict[str, typing.Any] = {
        "method": METHODS[method][0],
        "device": "cuda",
        "basis_representation": "spherical",
    }
    if method != "r2scan-3c":
        options["basis"] = "def2-svp"
    if mode == "df":
        options.update(
            density_fitting="cuda",
            auxiliary_basis=tmp_path / f"{method}-auxiliary.json",
        )
    if explicit_policy:
        options["policy"] = PrecisionPolicy()
    ordinary = PrecisionCalculator(**options)
    benchmark = native_calculator(method, "standard", mode, tmp_path)
    assert (
        ordinary.policy.to_dict()
        == benchmark.policy.to_dict()
        == {"profile": "standard", "target": None}
    )
    assert ordinary._options == benchmark._options
    backend.outputs = [result(executed_backend="cuda"), result(executed_backend="cuda")]
    reports = []
    for calculator in (ordinary, benchmark):
        reports.append(calculator.singlepoint(ATOMS).precision_validation)
        calculator.clear_cache()
    for report in reports:
        assert report.status == "strict_fp64" and report.solve_count == 1
        assert report.target is None and not report.errors
        assert report.solves[0].requested_precision == "fp64"
        assert report.solves[0].energy_tolerance == 1e-9
        assert report.solves[0].density_tolerance == 1e-5
        assert report.solves[0].screening_tolerance == 1e-12


def test_tight_is_a_cbs_only_preset(backend: SimpleNamespace) -> None:
    """CBS's strict escape must not silently change the HF/DFT profile contract."""
    policy = PrecisionPolicy("Tight")
    assert policy.to_dict() == {"profile": "tight", "target": None}
    with pytest.raises(NotImplementedError, match="specific to CCSDTCBSCalculator"):
        PrecisionCalculator(policy=policy)
    assert not backend.instances


@pytest.mark.parametrize("profile", ("standard", "fp64", "fast"))
def test_profiles_with_explicit_target_retain_the_complete_budget_audit(
    backend: SimpleNamespace, profile: str
) -> None:
    """A caller's requested error proof cannot disappear inside a speed preset."""
    backend.outputs = [result(), result(energy=-1 + 1e-8)]
    output = PrecisionCalculator(
        policy=PrecisionPolicy(profile, target=ENERGY)
    ).singlepoint(ATOMS, properties=("energy",))
    report = output.precision_validation
    assert report.status == "observed_met" and report.solve_count == 2
    assert report.target == ENERGY and report.errors[0].difference > 0
    assert backend.live is None


@pytest.mark.parametrize("profile", ("standard", "fp64"))
def test_standard_tightens_loose_controls_without_loosening_explicit_strict_ones(
    backend: SimpleNamespace, profile: str
) -> None:
    calculator = PrecisionCalculator(
        policy=profile,
        energy_tolerance=1e-4,
        density_tolerance=1e-12,
        screening_tolerance=None,
    )
    assert calculator._candidate._energy_tolerance == 1e-9
    assert calculator._candidate._density_tolerance == 1e-12
    assert calculator._candidate._screening_tolerance == 1e-12


@pytest.mark.parametrize("value", [0, -1, float("nan"), float("inf")])
@pytest.mark.parametrize(
    "name", ["energy_tolerance", "density_tolerance", "screening_tolerance"]
)
def test_fp64_rejects_invalid_controls_before_clamping(
    backend: SimpleNamespace, name: str, value: float
) -> None:
    with pytest.raises(ValueError, match="finite and positive"):
        PrecisionCalculator(policy="fp64", **{name: value})
    assert not backend.instances


@pytest.mark.parametrize("profile", ["", "fp32", 7, None, []])
def test_unknown_profiles_fail_before_native_setup(profile: typing.Any) -> None:
    with pytest.raises(ValueError):
        PrecisionPolicy(profile)


def test_fast_unsupported_backend_records_explicit_fp64_audit(
    backend: SimpleNamespace,
) -> None:
    """A fallback cannot be presented as a qualified mixed-precision execution."""
    backend.outputs = [result(), result()]
    output = PrecisionCalculator(policy="fast").singlepoint(ATOMS)
    report = output.precision_validation
    assert report.solve_count == 2 and report.status == "observed_met"
    assert "application_warmup_unavailable_on_backend" in report.fallback_reasons
    assert "budget_or_domain_requires_fp64_audit" in report.fallback_reasons
    assert report.budget == TargetErrorBudget(1e-5, 1e-4, 3e-5)


def strict_native_result(**changes: typing.Any) -> Result:
    """Minimal native HF evidence, which has no detailed operator inventory."""
    return result(
        executed_backend="cuda",
        precision={
            "requested_mode": "fp64",
            "effective_bits": 64,
            "operator_work_counters_valid": True,
            "mixed_stage_fock_builds": 0,
            "strict_stage_fock_builds": 4,
            "final_residual_audits": 1,
            **changes,
        },
    )


@pytest.mark.parametrize("profile", ("standard", "fast", "fp64"))
def test_unaudited_profiles_share_resident_scalar_lifetime(
    backend: SimpleNamespace, profile: str
) -> None:
    """Changing accuracy policy must not force a fresh native owner on replay."""
    backend.block_auto = True
    backend.outputs = [strict_native_result(), strict_native_result()]
    calculator = PrecisionCalculator(policy=profile, device="cuda")
    first = calculator.singlepoint(ATOMS)
    assert backend.live is calculator._candidate
    moved = (("H", (0, 0, -0.71)), ATOMS[1])
    second = calculator.singlepoint(moved)
    assert backend.live is calculator._candidate
    assert first.precision_validation.solve_count == 1
    assert second.precision_validation.solve_count == 1
    assert backend.calls[0][1] != backend.calls[-1][1]
    calculator.clear_cache()
    assert backend.live is None
    np.testing.assert_array_equal(first.forces, second.forces)


@pytest.mark.parametrize("profile", ("standard", "fast"))
@pytest.mark.parametrize(
    "damaged",
    [
        replace(strict_native_result(), converged=False),
        replace(strict_native_result(), energy=float("nan")),
        replace(strict_native_result(), forces=np.zeros((1, 3))),
        RuntimeError("execution failed"),
        KeyboardInterrupt(),
    ],
)
def test_shared_scalar_lifetime_releases_failed_publications(
    backend: SimpleNamespace, profile: str, damaged: Result | BaseException
) -> None:
    """Invalid results and cancellation release residency before another call."""
    backend.block_auto = True
    backend.outputs = [damaged, strict_native_result()]
    calculator = PrecisionCalculator(policy=profile, device="cuda")
    with pytest.raises((RuntimeError, ValueError, KeyboardInterrupt)):
        calculator.singlepoint(ATOMS)
    assert backend.live is None
    assert calculator.singlepoint(ATOMS).converged
    calculator.clear_cache()
    assert backend.live is None


@pytest.mark.parametrize("profile", ("standard", "fast"))
def test_shared_scalar_lifetime_releases_classification_failures(
    backend: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, profile: str
) -> None:
    """A completed solve is not publishable when its policy receipt fails."""
    backend.block_auto = True
    backend.outputs = [strict_native_result(), strict_native_result()]
    calculator = PrecisionCalculator(policy=profile, device="cuda")

    def fail_classification(**kwargs: typing.Any) -> None:
        raise RuntimeError("invalid classification receipt")

    with monkeypatch.context() as scope:
        scope.setattr(calculator, "_classify_candidate", fail_classification)
        with pytest.raises(RuntimeError, match="invalid classification receipt"):
            calculator.singlepoint(ATOMS)
    assert backend.live is None
    assert calculator.singlepoint(ATOMS).converged
    calculator.clear_cache()


@pytest.mark.parametrize("profile", ("standard", "fast"))
def test_budget_strict_fallback_is_independent_of_profile(
    backend: SimpleNamespace,
    profile: str,
) -> None:
    """A speed profile must not recreate an already strict owner for an audit."""
    backend.block_auto = True
    backend.outputs = [strict_native_result()]
    policy = PrecisionPolicy(profile, budget=TargetErrorBudget(1e-5, 1e-4, 3e-5))
    output = PrecisionCalculator(policy=policy, device="cuda").singlepoint(ATOMS)
    report = output.precision_validation
    assert len(backend.calls) == report.solve_count == 1
    assert report.status == "strict_standard_fallback"
    assert report.scope == "native_fp64"
    assert report.target is None and report.errors == ()
    assert "no-observable-audit" in report.reference


@pytest.mark.parametrize("profile", ("standard", "fast"))
def test_new_standard_controls_keep_single_solve_fallback(
    backend: SimpleNamespace, profile: str
) -> None:
    """A new convergence capability cannot create an extra fallback audit."""
    backend.standard_convergence = True
    backend.block_auto = True
    backend.outputs = [strict_native_result()]
    calculator = PrecisionCalculator(policy=profile, device="cuda")
    assert calculator._candidate._energy_tolerance == 1e-9
    assert calculator._candidate._density_tolerance == 1e-5
    output = calculator.singlepoint(ATOMS)
    assert len(backend.calls) == output.precision_validation.solve_count == 1
    assert output.precision_validation.errors == ()


@pytest.mark.parametrize(
    "changes",
    [
        {"final_residual_audits": 0},
        {"mixed_stage_fock_builds": 1},
        {"operator_work_counters_valid": False},
        {"effective_bits": 32},
        {"gradient": {"returned_mode": "mixed"}},
    ],
)
def test_fast_standard_fallback_requires_actual_strict_closure(
    backend: SimpleNamespace,
    changes: dict,
) -> None:
    backend.block_auto = True
    backend.outputs = [strict_native_result(**changes), strict_native_result()]
    output = PrecisionCalculator(policy="fast", device="cuda").singlepoint(ATOMS)
    assert output.precision_validation.solve_count == 2


def test_fast_standard_fallback_never_bypasses_explicit_target(
    backend: SimpleNamespace,
) -> None:
    backend.block_auto = True
    backend.outputs = [strict_native_result(), strict_native_result()]
    output = PrecisionCalculator(
        policy=PrecisionPolicy("fast", target=ENERGY),
        device="cuda",
    ).singlepoint(ATOMS, properties=("energy",))
    assert output.precision_validation.solve_count == 2
    assert output.precision_validation.status == "observed_met"


@pytest.mark.parametrize("warm_start", (False, True))
def test_fast_strict_hf_retains_checked_final_fock(
    backend: SimpleNamespace,
    warm_start: bool,
) -> None:
    """Physical closure belongs to the returned state, not its initial seed."""
    backend.block_auto = True
    native = strict_native_result(final_residual_audits=0, skipped_final_fock_builds=1)
    backend.outputs = [
        BatchItemResult(
            index=0,
            status=0,
            status_message="",
            bucket_id=0,
            warm_start_used=warm_start,
            warm_start_fallback=False,
            **{
                field.name: getattr(native, field.name)
                for field in fields(BatchItemResult)
                if hasattr(native, field.name)
            },
        )
    ]
    output = PrecisionCalculator(policy="fast", device="cuda").singlepoint(ATOMS)
    assert output.precision_validation.status == "strict_standard_fallback"
    assert output.precision_validation.solve_count == 1


def test_fast_retained_hf_fock_still_obeys_explicit_target(
    backend: SimpleNamespace,
) -> None:
    """Retained physical validation does not measure an observable difference."""
    backend.block_auto = True
    backend.outputs = [
        strict_native_result(final_residual_audits=0, skipped_final_fock_builds=1),
        strict_native_result(),
    ]
    output = PrecisionCalculator(
        policy=PrecisionPolicy("fast", target=ENERGY), device="cuda"
    ).singlepoint(ATOMS, properties=("energy",))
    assert output.precision_validation.solve_count == 2
    assert output.precision_validation.status == "observed_met"


def test_fast_fitted_hf_keeps_unavailable_work_counters_unknown(
    backend: SimpleNamespace,
) -> None:
    """The legacy fitted Standard endpoint remains usable without a census."""
    backend.block_auto = True
    native = strict_native_result(
        operator_work_counters_valid=False,
        strict_stage_fock_builds=0,
        final_residual_audits=0,
    )
    calculator = PrecisionCalculator(policy="fast", device="cuda")
    calculator._candidate._density_fitting_mode = 1
    backend.outputs = [native]
    output = calculator.singlepoint(ATOMS)
    assert output.precision_validation.status == "strict_standard_fallback"
    assert output.precision_validation.solve_count == 1
    assert output.precision["operator_work_counters_valid"] is False


@pytest.mark.parametrize("method", ("pbe-rks", "pbe0-rks"))
@pytest.mark.parametrize("proposal", ("xc", "matrix_product", "density_build"))
def test_budget_fock_accepts_strict_j_only_for_pure_xc_proposals(
    method: str,
    proposal: str,
    policy_library: typing.Any,
) -> None:
    """A strict replacement needs a real dtype census and physical closure."""
    from generativeqc.ks import resolve_ks_options

    calculator = SimpleNamespace(
        _library=policy_metadata(policy_library),
        _ks_options=resolve_ks_options(method, KsOptions()),
    )
    work = {
        "operator_work_counters_valid": True,
        "complete": True,
        "operator_inventory_complete": True,
        "strict_stage_fock_builds": 2,
        "strict_refinement_applied": True,
        "final_residual_audits": 1,
        "operators": [
            {
                "name": "coulomb_j",
                "storage": "fp64",
                "compute": "fp64",
                "accumulation": "fp64",
                "reduction": "fp64",
                "arithmetic_mode": "strict",
                "count": 5,
            },
            {
                "name": proposal,
                "compute": "fp32",
                "arithmetic_mode": "mixed",
                "count": 3,
            },
        ],
    }
    assert implementation._budget_fock_work_admitted(calculator, work) is (
        method == "pbe-rks"
    )
    # A strict final row cannot hide an unsupported approximate proposal row.
    work["operators"].append({**work["operators"][0], "compute": "fp16"})
    assert not implementation._budget_fock_work_admitted(calculator, work)
    work["operators"].pop()
    work["operators"][0]["compute"] = "fp16"
    assert not implementation._budget_fock_work_admitted(calculator, work)


@pytest.mark.parametrize(
    "method",
    (
        "lda-rks",
        "pbe-rks",
        "pbe0-rks",
        "b3lyp-rks",
        "r2scan-rks",
        "m06-2x-rks",
        "wb97m-v-rks",
    ),
)
def test_budget_fock_controls_use_shared_modules_and_new_native_capability(
    method: str,
    policy_library: typing.Any,
) -> None:
    from generativeqc.ks import resolve_ks_options

    calculator = SimpleNamespace(
        _library=policy_metadata(
            policy_library, generativeqc_application_fock_precision_version_v2=lambda: 2
        ),
        _ks_options=resolve_ks_options(method, KsOptions(grid=GridSpec(48, 16, 32))),
        _density_fitting_mode=0,
        _dispersion_method_ir=None,
    )
    budget = TargetErrorBudget(1e-5, 1e-4, 3e-5)
    select = implementation._budget_fock_controls
    assert select(calculator, budget, {}) == {
        "energy_tolerance": 1e-6,
        "density_tolerance": 1e-4,
        "screening_tolerance": 1e-10,
    }
    strict = {
        "energy_tolerance": 1e-12,
        "density_tolerance": 1e-10,
        "screening_tolerance": 1e-14,
    }
    assert select(calculator, budget, strict) == strict
    for requested, expected in ((1e-6, 1e-6), (5e-5, 5e-5), (1e-2, 1e-4)):
        selected = select(calculator, budget, {"density_tolerance": requested})
        assert selected["density_tolerance"] == expected
        assert selected["energy_tolerance"] == 1e-6
        assert selected["screening_tolerance"] == 1e-10
    for tighter in (
        TargetErrorBudget(1e-6, 1e-4),
        TargetErrorBudget(1e-5, 1e-5),
        TargetErrorBudget(1e-5, 1e-4, 1e-5),
    ):
        assert select(calculator, tighter, {}) == {}
    calculator._density_fitting_mode = 1
    assert select(calculator, budget, {}) == {}
    calculator._density_fitting_mode = 0
    calculator._dispersion_method_ir = object()
    assert select(calculator, budget, {})["density_tolerance"] == 1e-4
    calculator._dispersion_method_ir = None
    calculator._ks_options = resolve_ks_options(
        method, KsOptions(grid=GridSpec(24, 8, 16))
    )
    assert select(calculator, budget, {})["density_tolerance"] == 1e-4
    calculator._ks_options = resolve_ks_options(
        method, KsOptions(grid=GridSpec(48, 16, 32), xc_schedule="host_unfused")
    )
    assert select(calculator, budget, {}) == {}
    calculator._library = policy_metadata(policy_library)
    assert select(calculator, budget, {}) == {}
    calculator._ks_options = resolve_ks_options(
        method, KsOptions(grid=GridSpec(48, 16, 32))
    )
    calculator._library = policy_metadata(
        policy_library, generativeqc_application_fock_precision_version_v1=lambda: 1
    )
    assert select(calculator, budget, {}) == {}


@pytest.mark.parametrize(
    "missing", [None, "exchange_k", "coulomb_recurrence", "unqualified_gradient"]
)
def test_budget_fock_requires_actual_fp32_exchange_work(
    backend: SimpleNamespace, missing: str | None
) -> None:
    work = {
        "operator_work_counters_valid": True,
        "complete": True,
        "operator_inventory_complete": True,
        "strict_stage_fock_builds": 2,
        "mixed_stage_fock_builds": 5,
        "strict_refinement_applied": True,
        "final_residual_audits": 1,
        "operators": [
            {
                "name": name,
                "compute": "fp32",
                "accumulation": "fp64",
                "arithmetic_mode": "mixed",
                "count": 0 if name == missing else 5,
            }
            for name in ("coulomb_j", "exchange_k", "coulomb_recurrence")
        ],
    }
    if missing == "unqualified_gradient":
        # A complete mixed SCF census cannot qualify an unknown mixed force.
        # Cold proposals must retain the same audit fallback as warm replay.
        work["gradient"] = {
            "schema_version": 4,
            "owner": "python-stationary-cuda",
            "qualification": "unknown",
            "complete": True,
            "returned_mode": "mixed",
        }
    backend.outputs = [result(executed_backend="cuda", precision=work)]
    if missing:
        backend.outputs.append(result(executed_backend="cuda"))
    calculator = PrecisionCalculator(method="pbe0-rks", device="cuda", policy="fast")
    calculator._budget_fock = True
    from generativeqc.ks import resolve_ks_options

    calculator._candidate._ks_options = resolve_ks_options(
        "pbe0-rks", KsOptions(grid=GridSpec(48, 16, 32))
    )
    output = calculator.singlepoint(ATOMS)
    report = output.precision_validation
    assert report.status == ("observed_met" if missing else "qualified_budget_fock")
    assert report.solve_count == (2 if missing else 1)


def test_budget_fock_failure_keeps_attempt_and_bounded_strict_fallback(
    backend: SimpleNamespace,
) -> None:
    backend.outputs = [
        RuntimeError("injected Fock failure"),
        result(executed_backend="cuda"),
        result(executed_backend="cuda"),
    ]
    calculator = PrecisionCalculator(method="pbe0-rks", device="cuda", policy="fast")
    calculator._budget_fock = True
    report = calculator.singlepoint(ATOMS).precision_validation
    assert report.status == "observed_met" and report.solve_count == 3
    assert "budget_fock_failed_fp64_fallback" in report.fallback_reasons
    assert report.solves[0].error == "RuntimeError: injected Fock failure"
    assert report.solves[0].iterations is None and report.solves[0].fock_builds is None


@pytest.mark.parametrize(
    "missing",
    (
        None,
        "cold",
        "fallback",
        "inventory",
        "mixed",
        "exchange",
        "audit",
        "state",
        "qualified_gradient",
        "unqualified_gradient",
    ),
)
@pytest.mark.parametrize("explicit_target", (False, True))
@pytest.mark.parametrize("method", ("pbe-rks", "pbe0-rks"))
def test_fast_strict_warm_requires_complete_state_bound_evidence(
    backend: SimpleNamespace, missing: str | None, explicit_target: bool, method: str
) -> None:
    """Strict warm work avoids another solve only with a complete native proof.

    Incomplete inventories and stale audits exercise the safe fallback; an
    explicit observable target still costs an independent reference endpoint.
    """
    work = {
        "operator_work_counters_valid": True,
        "complete": True,
        "operator_inventory_complete": missing != "inventory",
        "effective_bits": 64,
        "mixed_stage_fock_builds": 0,
        "strict_stage_fock_builds": 1,
        "final_residual_audits": int(missing != "audit"),
        "returned_state_identity": "cuda-ks:17:5:9",
        "scf_fock_timeline": [
            {"kind": "strict_fock", "state": "cuda-ks:17:5:9", "count": 1},
            {
                "kind": "final_audit",
                "state": "cuda-ks:17:5:10" if missing == "state" else "cuda-ks:17:5:9",
                "count": 1,
            },
        ],
        "operators": [
            {
                "name": name,
                "storage": "fp64",
                "compute": "fp32" if missing == "mixed" else "fp64",
                "accumulation": "fp64",
                "reduction": "fp64",
                "arithmetic_mode": "strict",
                "count": int(not (name == "exchange_k" and missing == "exchange")),
            }
            for name in (
                "coulomb_j",
                "exchange_k",
                "xc",
                "fock_assembly",
                "physical_residual",
            )
        ],
    }
    if missing in ("qualified_gradient", "unqualified_gradient"):
        work["gradient"] = {
            "schema_version": 3,
            "qualification": f"{method}-budget-fp32-v1",
            "complete": missing == "qualified_gradient",
            "returned_mode": "mixed",
            "attempted_fp32_geometry_points": 80,
        }
    native = result(executed_backend="cuda", precision=work)
    candidate = BatchItemResult(
        index=0,
        status=0,
        status_message="",
        bucket_id=0,
        warm_start_used=missing != "cold",
        warm_start_fallback=missing == "fallback",
        **{
            field.name: getattr(native, field.name)
            for field in fields(BatchItemResult)
            if hasattr(native, field.name)
        },
    )
    backend.outputs = [candidate, result(executed_backend="cuda")]
    policy = PrecisionPolicy("fast", target=ENERGY if explicit_target else None)
    calculator = PrecisionCalculator(method=method, device="cuda", policy=policy)
    calculator._budget_native = True
    calculator._budget_fock = True
    from generativeqc.ks import resolve_ks_options

    calculator._candidate._ks_options = resolve_ks_options(method, KsOptions())
    report = calculator.singlepoint(ATOMS).precision_validation
    admitted = (
        missing in (None, "qualified_gradient")
        or (missing == "exchange" and method == "pbe-rks")
    ) and not explicit_target
    assert report.solve_count == (1 if admitted else 2)
    assert report.status == (
        "qualified_budget_fock_strict_warm" if admitted else "observed_met"
    )


@pytest.mark.parametrize(
    ("method", "has_exchange"),
    (
        ("pbe-rks", False),
        ("r2scan-rks", False),
        ("b3lyp-rks", True),
        ("m06-2x-rks", True),
        ("wb97m-v-rks", True),
    ),
)
def test_budget_fock_evidence_follows_the_exchange_graph(
    method: str, has_exchange: bool, policy_library: typing.Any
) -> None:
    """J-only graphs do not invent K, and strict range work cannot prove mixed K."""
    from generativeqc.ks import resolve_ks_options

    calculator = SimpleNamespace(
        _library=policy_metadata(policy_library),
        _ks_options=resolve_ks_options(method, KsOptions(grid=GridSpec(48, 16, 32))),
    )
    work = {
        "operator_work_counters_valid": True,
        "complete": True,
        "operator_inventory_complete": True,
        "strict_stage_fock_builds": 2,
        "strict_refinement_applied": True,
        "final_residual_audits": 1,
        "operators": [
            {
                "name": name,
                "compute": "fp32",
                "accumulation": "fp64",
                "arithmetic_mode": "mixed",
                "count": 5,
            }
            for name in ("coulomb_j", "coulomb_recurrence")
        ],
    }
    select = implementation._budget_fock_work_admitted
    assert select(calculator, work) is not has_exchange
    work["operators"].append(
        {
            "name": "exchange_k",
            "compute": "fp64",
            "accumulation": "fp64",
            "arithmetic_mode": "strict",
            "count": 5,
        }
    )
    assert select(calculator, work) is not has_exchange
    work["operators"].append(
        {
            "name": "exchange_k",
            "compute": "fp32",
            "accumulation": "fp64",
            "arithmetic_mode": "mixed",
            "count": 5,
        }
    )
    assert select(calculator, work)
    work["strict_refinement_applied"] = False
    assert not select(calculator, work)


@pytest.mark.parametrize("profile", ("standard", "fast", "fp64"))
def test_budget_selects_native_arithmetic_without_a_profile_privilege(
    backend: SimpleNamespace,
    profile: str,
) -> None:
    work = {
        "operator_work_counters_valid": True,
        "complete": True,
        "mixed_stage_fock_builds": 9,
        "strict_stage_fock_builds": 3,
        "post_scf_fock_builds": 0,
        "strict_refinement_applied": True,
        "final_residual_audits": 1,
        "operator_inventory_complete": True,
        "operators": [
            {
                "name": "xc",
                "compute": "fp32",
                "accumulation": "fp32",
                "arithmetic_mode": "mixed",
                "count": 9,
            }
        ],
    }
    backend.outputs = [result(executed_backend="cuda", precision=work)]
    budget = TargetErrorBudget(2e-5, 4e-4)
    calculator = PrecisionCalculator(
        method="pbe0-rks", device="cuda", policy=PrecisionPolicy(profile, budget=budget)
    )
    output = calculator.singlepoint(ATOMS)
    report = output.precision_validation
    assert calculator._candidate._ks_options._precision_budget == (2e-5, 4e-4, 0)
    assert report.status == "qualified_strict_final" and report.solve_count == 1
    assert report.target is None and report.errors == () and report.budget == budget
    assert report.scope == "qualification_not_per_call_observable_audit"
    assert len(backend.calls) == 1 and backend.live is calculator._candidate
    calculator.clear_cache()
    assert backend.live is None


@pytest.mark.parametrize("retries", (0, 1))
@pytest.mark.parametrize("warmup", (0, 9))
def test_budget_gradient_is_not_misreported_as_strict(
    backend: SimpleNamespace, retries: int, warmup: int
) -> None:
    """A gradient-only route needs no approximate SCF or duplicate audit solve."""
    work = {
        "operator_work_counters_valid": True,
        "complete": True,
        "operator_inventory_complete": True,
        "mixed_stage_fock_builds": warmup,
        "strict_stage_fock_builds": 3,
        "post_scf_fock_builds": 1,
        "final_residual_audits": 1,
        "gradient": {
            "schema_version": 1,
            "complete": True,
            "attempted_fp32_geometry_points": 300,
            "attempted_fp32_grid_points": 300,
            "fp64_gradient_retries": retries,
            "returned_mode": "fp64" if retries else "mixed",
        },
    }
    backend.outputs = [result(executed_backend="cuda", precision=work)]
    calculator = PrecisionCalculator(method="pbe0-rks", device="cuda", policy="fast")
    observed = calculator.singlepoint(ATOMS)
    report = observed.precision_validation
    assert report.solve_count == 1 and not report.errors
    assert report.gradient_admission == "pbe0-rks-budget-fp32-v1"
    assert report.status == (
        "qualified_strict_final" if retries else "qualified_mixed_gradient"
    )
    assert ("native_gradient_retried_fp64" in report.fallback_reasons) == bool(retries)
    assert "fp32_gradient_not_qualified" not in report.fallback_reasons
    calculator.clear_cache()


@pytest.mark.parametrize(
    "missing", ["complete", "operator_work_counters_valid", "strict_refinement_applied"]
)
def test_fast_incomplete_native_evidence_never_claims_qualification(
    backend: SimpleNamespace, missing: str
) -> None:
    work = {
        "operator_work_counters_valid": True,
        "complete": True,
        "mixed_stage_fock_builds": 9,
        "strict_stage_fock_builds": 3,
        "strict_refinement_applied": True,
        "final_residual_audits": 1,
    }
    work[missing] = False
    backend.outputs = [
        result(executed_backend="cuda", precision=work),
        result(executed_backend="cuda"),
    ]
    report = (
        PrecisionCalculator(method="pbe0-rks", device="cuda", policy="fast")
        .singlepoint(ATOMS)
        .precision_validation
    )
    assert report.status == "observed_met" and report.solve_count == 2


def test_fast_explicit_target_is_still_an_observable_evidence_request(
    backend: SimpleNamespace,
) -> None:
    backend.outputs = [result(executed_backend="cuda"), result(executed_backend="cuda")]
    report = (
        PrecisionCalculator(
            method="pbe0-rks",
            device="cuda",
            policy=PrecisionPolicy("fast", target=ENERGY),
        )
        .singlepoint(ATOMS, properties=("energy",))
        .precision_validation
    )
    assert report.solve_count == 2 and report.target == ENERGY
    assert report.status == "observed_met"


def test_arithmetic_budget_is_not_a_target_accuracy_audit() -> None:
    for profile in ("standard", "fast", "fp64", "tight", "balanced", "audit_auto"):
        with pytest.raises(TypeError, match="TargetErrorBudget"):
            PrecisionPolicy(profile, budget=ENERGY)
        budget = TargetErrorBudget(1e-5, 1e-4)
        assert PrecisionPolicy(profile, budget=budget).budget == budget


@pytest.mark.parametrize("transport_v2", (False, True))
@pytest.mark.parametrize("tight_controls", (False, True))
@pytest.mark.parametrize("tight_budget", (False, True))
def test_equal_targets_select_equal_execution_across_presets(
    backend: SimpleNamespace,
    transport_v2: bool,
    tight_controls: bool,
    tight_budget: bool,
) -> None:
    """The target contract, not its preset spelling, selects the native route.

    Exercise both current and KS transports, actual native budget selection,
    and independently tighter SCF ceilings. A scalar SCF tolerance is not an
    authorization to infer a force-error allowance.
    """
    backend.transport_v2 = transport_v2
    backend.fock_precision = True
    budget = (
        TargetErrorBudget(1e-9, 1e-7, 3e-8)
        if tight_budget
        else TargetErrorBudget(1e-5, 1e-4, 3e-5)
    )
    requested = (
        {
            "energy_tolerance": 1e-12,
            "density_tolerance": 1e-10,
            "screening_tolerance": 1e-14,
        }
        if tight_controls
        else {}
    )
    selected = []
    for profile in ("standard", "fast", "fp64"):
        policy = PrecisionPolicy(profile, budget=budget)
        calculator = PrecisionCalculator(
            method="pbe0-rks", device="cuda", policy=policy, **requested
        )
        owner = calculator._candidate
        controls = tuple(
            getattr(owner, "_" + name)
            for name in (
                "energy_tolerance",
                "density_tolerance",
                "screening_tolerance",
            )
        )
        selected.append(
            (
                owner.options["precision"],
                controls,
                owner._application_precision_budget,
                owner._ks_options._precision_budget,
                calculator._budget_fock,
            )
        )
        if tight_controls:
            assert controls == (1e-12, 1e-10, 1e-14)
        assert calculator._budget_fock is not tight_budget
        calculator.clear_cache()
    assert selected[1:] == selected[:-1]
    assert (
        PrecisionPolicy("fast").budget
        == PrecisionPolicy(
            "standard", budget=TargetErrorBudget(1e-5, 1e-4, 3e-5)
        ).budget
    )


def test_target_scope_and_precision_ownership() -> None:
    with pytest.raises(ValueError, match="relaxed-target"):
        PrecisionPolicy(target=replace(ENERGY, scope="fixed_density"))
    with pytest.raises(TypeError, match="TargetAccuracy"):
        PrecisionPolicy(target={})
    for conflicting in ("precision", "target_accuracy"):
        with pytest.raises(ValueError, match="through policy"):
            PrecisionCalculator(**{conflicting: "auto"})


def test_success_accounts_for_both_endpoints_and_owned_inputs(
    backend: SimpleNamespace,
) -> None:
    native_work = {
        "operator_work_counters_valid": True,
        "mixed_stage_fock_builds": 2,
        "strict_stage_fock_builds": 3,
        "post_scf_fock_builds": 1,
    }
    candidate = result(precision=native_work)
    backend.outputs = [candidate, result(-1.0 + 1e-9)]
    calculator = PrecisionCalculator(policy=PrecisionPolicy(target=ENERGY))
    observed = calculator.singlepoint(
        iter(ATOMS), properties=iter(("energy",)), charge=np.int64(0)
    )
    report = observed.precision_validation
    assert report.status == "observed_met" and report.solve_count == 2
    assert observed.energy == candidate.energy and observed.precision is native_work
    assert report.solves[0].fock_builds == 6 and report.solves[1].fock_builds is None
    assert all(stage.force_evaluations == 0 for stage in report.solves)
    assert report.endpoint_seconds >= sum(stage.seconds for stage in report.solves)
    assert backend.calls[0][1:] == backend.calls[1][1:]
    assert backend.live is None
    assert calculator.capabilities.supports_batch
    assert not calculator.capabilities.supported_second_order
    assert json.loads(json.dumps(report.to_dict(), allow_nan=False))["solve_count"] == 2


def test_fallback_requires_its_own_verification(backend: SimpleNamespace) -> None:
    candidate, strict, tighter = result(force=1e-3), result(force=1e-8), result()
    backend.outputs = [candidate, strict, tighter]
    output = PrecisionCalculator(policy="balanced").singlepoint(ATOMS)
    report = output.precision_validation
    np.testing.assert_array_equal(output.forces, strict.forces)
    assert report.solve_count == 3 and report.status == "observed_met"
    assert any(not error.met for error in report.rejected_errors)
    assert all(error.met for error in report.errors)
    assert "candidate_exceeded_observable_budget" in report.fallback_reasons
    assert report.solves[-1].role == "fp64_fallback_verification"
    for name in ("energy_tolerance", "density_tolerance", "screening_tolerance"):
        assert getattr(report.solves[-1], name) < getattr(report.solves[-2], name)


def test_failed_fallback_raises_with_observed_error_and_bounded_work(
    backend: SimpleNamespace,
) -> None:
    backend.outputs = [result(force=1e-2), result(force=1e-3), result()]
    with pytest.raises(PrecisionBudgetError) as failure:
        PrecisionCalculator(policy="balanced").singlepoint(ATOMS)
    report = failure.value.validation
    assert report.status == "observed_unmet" and report.solve_count == 3
    assert any(not error.met for error in report.errors)
    assert backend.live is None and not backend.outputs


def test_rms_and_maximum_are_independent_requirements(backend: SimpleNamespace) -> None:
    # One nonzero component passes the maximum allowance but fails RMS.
    backend.outputs = [result(force=1e-4), result(), result()]
    report = (
        PrecisionCalculator(policy="audit_auto").singlepoint(ATOMS).precision_validation
    )
    errors = {
        error.norm: error
        for error in report.rejected_errors
        if error.observable == "forces"
    }
    assert errors["max_abs"].met and not errors["rms"].met
    assert errors["rms"].difference == pytest.approx(1e-4 / np.sqrt(6))


@pytest.mark.parametrize("reference,expected", [(0.0, False), (2.0, True)])
def test_relative_allowance_uses_reference_norm(
    backend: SimpleNamespace, reference: float, expected: bool
) -> None:
    target = TargetAccuracy(
        (ObservableTarget("energy", "absolute", "Eh", relative=1e-4),)
    )
    backend.outputs = [result(reference + 1e-5), result(reference), result(reference)]
    report = (
        PrecisionCalculator(policy=PrecisionPolicy(target=target))
        .singlepoint(ATOMS)
        .precision_validation
    )
    assert (report.solve_count == 2) is expected
    assert report.errors[0].allowance == abs(reference) * 1e-4


@pytest.mark.parametrize(
    "damaged",
    [
        result(energy=float("nan")),
        result(forces=np.zeros((1, 3))),
        result(converged=False),
    ],
)
def test_invalid_reference_never_passes(
    backend: SimpleNamespace, damaged: Result
) -> None:
    backend.outputs = [result(), damaged]
    with pytest.raises((ValueError, RuntimeError)):
        PrecisionCalculator(policy="balanced").singlepoint(ATOMS)
    assert backend.live is None


@pytest.mark.parametrize(
    "profile,device,mode",
    [
        ("audit_auto", "cuda", "auto"),
        ("audit_auto", "cpu", "fp64"),
        ("balanced", "cuda", "fp64"),
        ("strict", "cuda", "fp64"),
    ],
)
def test_scf_risk_is_separate_from_gradient_admission(
    backend: SimpleNamespace, profile: str, device: str, mode: str
) -> None:
    backend_name = "cuda" if device == "cuda" else "cpu_reference"
    backend.outputs = [result(executed_backend=backend_name)] * 2
    report = (
        PrecisionCalculator(policy=profile, device=device, device_id=2)
        .singlepoint(ATOMS)
        .precision_validation
    )
    assert report.solves[0].requested_precision == mode
    assert report.profile == profile
    assert report.solves[1].requested_precision == "fp64"
    assert all(
        instance.options["device"] == device and instance.options["device_id"] == 2
        for instance in backend.instances
    )
    assert report.gradient_admission == "no-application-qualified-fp32-gradient-route"


def test_unavailable_auto_route_uses_fp64(backend: SimpleNamespace) -> None:
    backend.block_auto = True
    backend.outputs = [result(executed_backend="cuda")] * 2
    report = (
        PrecisionCalculator(policy="audit_auto", device="cuda")
        .singlepoint(ATOMS)
        .precision_validation
    )
    assert report.solves[0].requested_precision == "fp64"
    assert "auto_scf_unavailable_for_model" in report.fallback_reasons


@pytest.mark.parametrize(
    "outputs",
    [[RuntimeError("execution failed")], [result(), RuntimeError("execution failed")]],
)
def test_native_failures_release_owners_and_are_not_hidden(
    backend: SimpleNamespace, outputs: list
) -> None:
    backend.outputs = outputs
    with pytest.raises(RuntimeError, match="execution failed"):
        PrecisionCalculator(policy="balanced").singlepoint(ATOMS)
    assert backend.live is None


def test_cuda_request_cannot_silently_execute_on_cpu(backend: SimpleNamespace) -> None:
    backend.outputs = [result()]
    with pytest.raises(RuntimeError, match="requested backend"):
        PrecisionCalculator(device="cuda").singlepoint(ATOMS)
    assert backend.live is None


def test_force_only_budget_still_rejects_nonfinite_energy(
    backend: SimpleNamespace,
) -> None:
    target = TargetAccuracy(
        (ObservableTarget("forces", "max_abs", "Eh/bohr", absolute=1e-5),)
    )
    backend.outputs = [result(energy=float("nan"))]
    with pytest.raises(ValueError, match="finite"):
        PrecisionCalculator(policy=PrecisionPolicy(target=target)).singlepoint(ATOMS)
    assert len(backend.calls) == 1 and backend.live is None


def test_force_shape_must_match_the_actual_molecule(backend: SimpleNamespace) -> None:
    backend.outputs = [result(forces=np.zeros((1, 3)))]
    with pytest.raises(ValueError, match="atom count"):
        PrecisionCalculator().singlepoint(ATOMS)
    assert len(backend.calls) == 1 and backend.live is None


@pytest.mark.parametrize("properties", [("energy",), ("energy", "hessian"), "energy"])
def test_incomplete_property_request_fails_before_solve(
    backend: SimpleNamespace, properties: typing.Any
) -> None:
    with pytest.raises((ValueError, TypeError)):
        PrecisionCalculator(policy="balanced").singlepoint(ATOMS, properties=properties)
    assert not backend.calls


def test_mismatched_model_is_rejected_before_reference_execution(
    backend: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    calculator = PrecisionCalculator(policy="balanced")
    reference = calculator._reference()
    monkeypatch.setattr(
        reference,
        "resolved_model",
        lambda *args, **kwargs: ResolvedModel("rhf", "other-geometry", "orbital", 2),
    )
    monkeypatch.setattr(calculator, "_reference", lambda **kwargs: reference)
    backend.outputs = [result()]
    with pytest.raises(ValueError, match="scientific model"):
        calculator.singlepoint(ATOMS)
    assert len(backend.calls) == 1


@pytest.mark.parametrize("profile", ("fast", "audit_auto"))
def test_property_fallback_preserves_later_energy_only_auto(
    backend: SimpleNamespace, profile: str
) -> None:
    backend.auto_properties = frozenset({"energy"})
    backend.outputs = [result(executed_backend="cuda")] * 4
    calculator = PrecisionCalculator(
        method="pbe0-rks",
        device="cuda",
        policy=PrecisionPolicy(profile, target=ENERGY),
    )
    assert calculator.capabilities.supported_properties == {"energy", "forces"}
    forces = calculator.singlepoint(ATOMS, properties=("energy", "forces"))
    report = forces.precision_validation
    assert report.status == "observed_met" and report.solve_count == 2
    assert all(stage.requested_precision == "fp64" for stage in report.solves)
    assert "auto_properties_unavailable_for_model" in report.fallback_reasons
    energy = calculator.singlepoint(ATOMS, properties=("energy",))
    assert energy.precision_validation.solves[0].requested_precision == "auto"
    assert (
        "auto_properties_unavailable_for_model"
        not in energy.precision_validation.fallback_reasons
    )
    assert backend.live is None


@pytest.fixture
def cuda_constructor(
    monkeypatch: pytest.MonkeyPatch, policy_library: typing.Any
) -> None:
    """Use actual scientific resolution and capability gates without a GPU."""
    from generativeqc import _native

    def available(method: int, pointer: object) -> int:
        ctypes.cast(pointer, ctypes.POINTER(ctypes.c_int32))[0] = 1
        return _native.STATUS_SUCCESS

    library = policy_metadata(
        policy_library,
        generativeqc_ks_options_version=lambda: 1,
        generativeqc_application_precision_version_v1=lambda: 1,
        generativeqc_method_available=available,
    )
    monkeypatch.setattr(_native, "load_library", lambda **kwargs: library)
    install_registry_stub(library, frozenset({"energy"}))


@pytest.mark.parametrize("profile", ("standard", "fast", "audit_auto"))
def test_candidate_keeps_model_snapshot_when_basis_file_disappears(
    cuda_constructor: None,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    profile: str,
) -> None:
    """Execution selection must not reopen an already resolved scientific input."""
    import generativeqc.calculator as calculator_module

    snapshot = Calculator(basis="sto-3g", device="cuda", initial_guess=None)._basis
    path = tmp_path / "orbital.json"
    snapshot.write(path)
    original = calculator_module._native_method_capabilities

    def remove_resolved_input(*arguments: typing.Any) -> MethodCapabilities:
        path.unlink(missing_ok=True)
        return original(*arguments)

    monkeypatch.setattr(
        calculator_module, "_native_method_capabilities", remove_resolved_input
    )
    calculator = PrecisionCalculator(
        method="pbe0-rks",
        basis=path,
        device="cuda",
        initial_guess=None,
        policy=profile,
    )
    assert not path.exists()
    assert calculator._candidate._basis.identity == snapshot.identity
    assert calculator._options["basis"].identity == snapshot.identity
    assert calculator._candidate_precision == (
        "fp64" if profile == "standard" else "auto"
    )


def test_failed_execution_admission_restores_the_complete_strict_owner(
    cuda_constructor: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A rejected AUTO attempt must not leave budget, controls or capabilities behind."""
    original = Calculator._initialize_execution

    def reject_after_partial_admission(self: Calculator, **options: typing.Any) -> None:
        original(self, **options)
        if self._precision_mode == _native.PRECISION_AUTO:
            self._energy_tolerance = 123.0
            self._capabilities = replace(
                self._capabilities, supported_properties=frozenset()
            )
            raise NotImplementedError("injected AUTO admission failure")

    monkeypatch.setattr(
        Calculator, "_initialize_execution", reject_after_partial_admission
    )
    calculator = PrecisionCalculator(
        method="pbe0-rks", device="cuda", initial_guess=None, policy="fast"
    )
    assert calculator._candidate_precision == "fp64"
    assert calculator._candidate._precision_mode == _native.PRECISION_FP64
    assert calculator._candidate._application_precision_budget is None
    assert calculator._candidate.ks_options._precision_budget is None
    assert (
        calculator._candidate._energy_tolerance
        == calculator._options["energy_tolerance"]
    )
    assert calculator._candidate.capabilities.supported_properties == {
        "energy",
        "forces",
    }


@pytest.mark.parametrize("method", ("m06-2x-rks", "mn15-rks"))
@pytest.mark.parametrize("profile", ("fast", "audit_auto"))
def test_split_hybrid_policy_uses_the_shared_auto_scf(
    cuda_constructor: None, method: str, profile: str
) -> None:
    calculator = PrecisionCalculator(
        method=method,
        device="cuda",
        initial_guess=None,
        ks_options=KsOptions(grid=GridSpec(16, 8, 16)),
        policy=profile,
    )
    assert calculator._candidate_precision == "auto"
    assert calculator._candidate.capabilities.supported_properties == {
        "energy",
        "forces",
    }
    assert calculator.capabilities.supported_properties == {"energy", "forces"}
    direct = Calculator(
        method=method,
        device="cuda",
        precision="auto",
        initial_guess=None,
        ks_options=KsOptions(grid=GridSpec(16, 8, 16)),
    )
    assert direct.capabilities.supported_properties == {"energy", "forces"}


@pytest.mark.parametrize(
    ("method", "candidate"),
    (("pbe-rks", "auto"), ("pbe0-rks", "fp64"), ("m06-2x-rks", "fp64")),
)
@pytest.mark.parametrize("profile", ("fast", "audit_auto"))
def test_density_fitted_force_context_selects_admitted_precision(
    cuda_constructor: None, method: str, candidate: str, profile: str
) -> None:
    """Allow fitted PBE preconvergence without exposing second order on the facade."""
    calculator = PrecisionCalculator(
        method=method,
        device="cuda",
        density_fitting="cuda",
        initial_guess=None,
        ks_options=KsOptions(grid=GridSpec(16, 8, 16)),
        policy=profile,
    )
    assert calculator._candidate_precision == candidate
    assert calculator.capabilities.supported_properties == {"energy", "forces"}
    assert not calculator.capabilities.supported_second_order


def test_fast_keeps_resolved_custom_ks_composition(cuda_constructor: None) -> None:
    """Adding arithmetic controls cannot erase a resolved exact-exchange term."""
    from generativeqc_compiler.method import resolve_method

    pbe = resolve_method("PBE")
    custom = replace(
        pbe,
        identifier="PBE-plus-exchange",
        primitives=(*pbe.primitives, resolve_method("PBE0").primitives[1]),
    )
    original = Calculator(
        method="pbe-rks",
        device="cuda",
        initial_guess=None,
        ks_options=KsOptions(grid=GridSpec(16, 8, 16), composition=custom),
    )
    resolved = original.ks_options
    calculator = PrecisionCalculator(
        method="pbe-rks",
        device="cuda",
        initial_guess=None,
        ks_options=resolved,
        policy="fast",
    )
    assert calculator._candidate_precision == "auto"
    assert calculator._candidate.ks_options.method_ir.identity == custom.identity
    assert calculator._reference().ks_options.method_ir.identity == custom.identity
    assert calculator._candidate.ks_options.coefficients == (1.0, 1.0, -0.125)
    assert resolved._precision_budget is None


def test_fast_property_fallback_audits_the_implicit_force_budget(
    backend: SimpleNamespace,
) -> None:
    backend.auto_properties = frozenset({"energy"})
    backend.outputs = [result(executed_backend="cuda")] * 2
    output = PrecisionCalculator(
        method="pbe0-rks", device="cuda", policy="fast"
    ).singlepoint(ATOMS)
    report = output.precision_validation
    assert report.status == "observed_met" and report.solve_count == 2
    assert all(stage.requested_precision == "fp64" for stage in report.solves)
    assert {(error.observable, error.norm) for error in report.errors} == {
        ("energy", "absolute"),
        ("forces", "max_abs"),
        ("forces", "rms"),
    }


def test_strict_property_fallback_keeps_v2_budget_only_on_candidate(
    backend: SimpleNamespace,
) -> None:
    """A strict SCF force consumer receives the request, never the audit owner."""
    backend.transport_v2 = True
    backend.auto_properties = frozenset({"energy"})
    backend.outputs = [result(executed_backend="cuda")] * 2
    calculator = PrecisionCalculator(method="pbe0-rks", device="cuda", policy="fast")
    output = calculator.singlepoint(ATOMS)
    candidate, reference = (entry[0] for entry in backend.calls)
    assert candidate._application_precision_budget == calculator.policy.budget
    assert candidate.options["precision"] == "fp64"
    assert reference._application_precision_budget is None
    assert reference.options["precision"] == "fp64"
    assert calculator._candidate_precision == "auto"
    assert output.precision_validation.status == "observed_met"
    assert output.precision_validation.solve_count == 2


@pytest.mark.parametrize(
    "qualification",
    ("b3lyp-rks-budget-fp32-v1", "m06-2x-rks-budget-fp32-v1", "unknown", None),
)
def test_v2_gradient_evidence_does_not_invent_a_complete_scf_inventory(
    backend: SimpleNamespace, qualification: str | None
) -> None:
    backend.transport_v2 = True
    work = {
        "complete": False,
        "operator_inventory_complete": False,
        "gradient": {
            "schema_version": 2,
            "complete": True,
            "qualification": qualification,
            "attempted_fp32_geometry_points": 800,
            "attempted_fp32_grid_points": 800,
            "fp64_gradient_retries": 0,
            "returned_mode": "mixed",
        },
    }
    backend.outputs = [
        result(executed_backend="cuda", precision=work),
        result(executed_backend="cuda"),
    ]
    output = PrecisionCalculator(
        method="pbe0-rks", device="cuda", policy="fast"
    ).singlepoint(ATOMS)
    qualified = qualification in (
        "b3lyp-rks-budget-fp32-v1",
        "m06-2x-rks-budget-fp32-v1",
    )
    assert output.precision_validation.solve_count == (1 if qualified else 2)
    assert output.precision_validation.status == (
        "qualified_mixed_gradient" if qualified else "observed_met"
    )
    assert output.precision["operator_inventory_complete"] is False


@pytest.mark.parametrize("points", (0, 9216))
@pytest.mark.parametrize("schema", (2, 4))
@pytest.mark.parametrize(
    "method,owner,qualification,recognized",
    (
        ("pbe0-rks", "python-stationary-cuda", "pbe0-df-rks-budget-fp32-v1", True),
        (
            "wb97m-v-rks",
            "python-composite-stationary-cuda",
            "wb97m-v-rks-budget-fp32-v1",
            True,
        ),
        (
            "wb97m-v-rks",
            "python-composite-stationary-cuda",
            "wb97m-v-df-rks-budget-fp32-v1",
            True,
        ),
        ("wb97m-v-rks", "python-stationary-cuda", "wb97m-v-rks-budget-fp32-v1", False),
        (
            "pbe0-rks",
            "python-composite-stationary-cuda",
            "pbe0-df-rks-budget-fp32-v1",
            False,
        ),
    ),
)
def test_consumer_gradient_evidence_is_not_a_native_scf_census(
    backend: SimpleNamespace,
    points: int,
    schema: int,
    method: str,
    owner: str,
    qualification: str,
    recognized: bool,
) -> None:
    backend.transport_v2 = True
    backend.block_auto = True
    work = {
        "complete": False,
        "operator_inventory_complete": False,
        "gradient": {
            "schema_version": schema,
            "owner": owner,
            "complete": True,
            "qualification": qualification,
            "capability_fallback": "missing optional work counters"
            if not points
            else None,
            "attempted_fp32_geometry_points": points,
            "attempted_fp32_grid_points": 0,
            "fp64_gradient_retries": 0,
            "returned_mode": "mixed" if points else "fp64",
        },
    }
    backend.outputs = [
        result(executed_backend="cuda", precision=work),
        result(executed_backend="cuda"),
    ]
    output = PrecisionCalculator(
        method=method, device="cuda", policy="fast"
    ).singlepoint(ATOMS)
    report = output.precision_validation
    assert report.solve_count == (1 if points and schema == 4 and recognized else 2)
    assert output.precision["operator_inventory_complete"] is False
    assert "fp32_grid_storage_unavailable" not in report.fallback_reasons
    assert ("fp32_geometry_capability_unavailable" in report.fallback_reasons) == (
        schema == 4 and recognized and not points
    )


def test_nonlocal_fast_uses_real_strict_scf_policy(backend: SimpleNamespace) -> None:
    """An accepted AUTO keyword cannot be mistaken for admitted mixed SCF work."""
    from generativeqc.ks import resolve_ks_options

    backend.transport_v2 = True
    options = resolve_ks_options("wb97m-v-rks", KsOptions(grid=GridSpec(48, 16, 32)))
    calculator = PrecisionCalculator(
        method="wb97m-v-rks", ks_options=options, device="cuda", policy="fast"
    )
    assert calculator._candidate_precision == "fp64"
    assert (
        calculator._candidate._application_precision_budget == calculator.policy.budget
    )
    assert all(
        instance.options["precision"] == "fp64" for instance in backend.instances
    )


@pytest.mark.parametrize(
    "electronic",
    (
        "r2scan-rks-budget-fp32-v1",
        "r2scan-df-rks-budget-fp32-v1",
        "r2scan-df-rks-treutler-budget-fp32-v1",
    ),
)
def test_composite_gradient_admission_requires_all_canonical_correction_sources(
    electronic: str,
    policy_library: typing.Any,
) -> None:
    """A complete electronic record alone cannot certify another corrected graph."""
    from generativeqc.dispersion import (
        D4CorrectionResult,
        GCPCorrectionResult,
        R2SCAN3CCorrectionResult,
    )
    from generativeqc_compiler.method import resolve_method

    gradient = np.zeros((2, 3))
    d4 = D4CorrectionResult(0, 0.0, 0.0, 0.0, gradient, None, "cuda", "")
    gcp = GCPCorrectionResult(0, 0.0, gradient, "cpu", "", "native", "graph")
    correction = R2SCAN3CCorrectionResult(0, 0.0, gradient, "cuda+cpu", "", d4, gcp)
    calculator = SimpleNamespace(
        _dispersion_method_ir=resolve_method("R2SCAN-3c"),
        _library=policy_library,
    )

    def admitted(
        calculator: typing.Any, observed: Result, qualification: str
    ) -> str | None:
        from generativeqc._precision_candidate import classify_candidate

        precision = {
            "gradient": {
                "complete": True,
                "qualification": qualification,
                "schema_version": 4 if "-df-" in qualification else 2,
                "owner": "python-stationary-cuda",
            }
        }
        _, reasons, name = classify_candidate(
            calculator,
            replace(observed, precision=precision),
            target=ENERGY,
            budget_native=False,
            budget_fock=False,
            forces=True,
            precision="fp64",
            budget=None,
        )
        return name if reasons & 1 else None

    assert admitted(
        calculator, result(dispersion=correction), electronic
    ) == electronic.replace("r2scan-", "r2scan-3c-", 1)
    for invalid in (
        None,
        replace(correction, status=1),
        replace(correction, gradient=None),
        replace(correction, backend="cpu"),
        replace(correction, d4=replace(d4, status=1)),
        replace(correction, gcp=replace(gcp, status=1)),
    ):
        assert admitted(calculator, result(dispersion=invalid), electronic) is None
    assert (
        admitted(calculator, result(dispersion=correction), "pbe0-rks-budget-fp32-v1")
        is None
    )
    calculator._dispersion_method_ir = resolve_method("PBE0")
    assert admitted(calculator, result(dispersion=correction), electronic) is None


def test_uncertified_correction_cannot_bypass_audit_via_qualified_xc_warmup(
    backend: SimpleNamespace,
) -> None:
    from generativeqc_compiler.method import resolve_method

    backend.transport_v2 = True
    work = {
        "complete": True,
        "operator_inventory_complete": True,
        "operator_work_counters_valid": True,
        "mixed_stage_fock_builds": 2,
        "strict_stage_fock_builds": 2,
        "post_scf_fock_builds": 0,
        "strict_refinement_applied": True,
        "final_residual_audits": 1,
        "operators": [
            {
                "name": "xc",
                "compute": "fp32",
                "accumulation": "fp32",
                "arithmetic_mode": "mixed",
                "count": 2,
            }
        ],
        "gradient": {
            "schema_version": 2,
            "complete": True,
            "qualification": "r2scan-rks-budget-fp32-v1",
            "attempted_fp32_geometry_points": 800,
            "attempted_fp32_grid_points": 800,
            "fp64_gradient_retries": 0,
            "returned_mode": "mixed",
        },
    }
    backend.outputs = [
        result(executed_backend="cuda", precision=work),
        result(executed_backend="cuda"),
    ]
    calculator = PrecisionCalculator(method="pbe0-rks", device="cuda", policy="fast")
    calculator._candidate._dispersion_method_ir = resolve_method("PBE-D4(BJ-EEQ-ATM)")
    report = calculator.singlepoint(ATOMS).precision_validation
    assert report.solve_count == 2
    assert report.status == "observed_met"
    assert "geometry_correction_not_qualified" in report.fallback_reasons


@pytest.mark.parametrize("collected,tasks", ((True, 17), (False, 17), (True, 0)))
@pytest.mark.parametrize(
    "qualification", ("rhf-budget-fp32-v1", "rhf-df-shell-budget-fp32-v1")
)
def test_hf_v3_needs_actual_weighted_work_not_a_fictitious_xc_census(
    backend: SimpleNamespace, collected: bool, tasks: int, qualification: str
) -> None:
    backend.transport_v2 = True
    work = {
        "complete": False,
        "operator_inventory_complete": False,
        "gradient": {
            "schema_version": 3,
            "complete": True,
            "qualification": qualification,
            "attempted_fp32_geometry_points": 0,
            "attempted_fp32_grid_points": 0,
            "weighted_task_counters_collected": collected,
            "attempted_fp32_weighted_tasks": tasks,
            "attempted_fp32_primitive_sources": tasks * 4,
            "returned_mode": "mixed",
        },
    }
    backend.outputs = [
        result(executed_backend="cuda", precision=work),
        result(executed_backend="cuda"),
    ]
    output = PrecisionCalculator(
        method="rhf", device="cuda", policy="fast"
    ).singlepoint(ATOMS)
    accepted = collected and tasks > 0
    assert output.precision_validation.solve_count == (1 if accepted else 2)
    assert output.precision_validation.status == (
        "qualified_mixed_gradient" if accepted else "observed_met"
    )
    assert (
        "fp32_grid_storage_unavailable"
        not in output.precision_validation.fallback_reasons
    )
