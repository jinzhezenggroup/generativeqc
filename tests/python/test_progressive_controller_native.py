"""Native HF endpoint coverage for the typed #192 deterministic controller."""

from typing import Any

import pytest
from generativeqc import Calculator
from generativeqc.accuracy import ObservableTarget, TargetAccuracy
from generativeqc.progressive_controller import (
    ProgressiveBudget,
    TargetProblem,
    make_deterministic_hf_plan,
    run_progressive_hf,
)

ATOMS = (("H", (0.0, 0.0, -0.7)), ("H", (0.1, 0.0, 0.7)))
ACCURACY = TargetAccuracy(
    (
        ObservableTarget("energy", "absolute", "Eh", absolute=1.0e-8),
        ObservableTarget("forces", "max_abs", "Eh/bohr", absolute=1.0e-7),
    )
)


def calculators(
    *,
    source_iterations: int = 20,
    method: str = "rhf",
    fitted: bool = False,
    seedless: bool = False,
) -> tuple[Calculator, Calculator]:
    source = Calculator(
        basis="sto-3g",
        method=method,
        initial_guess=None if seedless else "auto",
        max_iterations=source_iterations,
        energy_tolerance=1.0e-7,
        density_tolerance=1.0e-6,
    )
    target = Calculator(
        basis="def2-svp",
        method=method,
        density_fitting="cpu" if fitted else "none",
        initial_guess=None if seedless else "auto",
        max_iterations=100,
        energy_tolerance=1.0e-12,
        density_tolerance=1.0e-10,
        screening_tolerance=1.0e-14,
        target_accuracy=ACCURACY,
    )
    return source, target


@pytest.mark.parametrize("fitted", [False, True])
@pytest.mark.parametrize("method,charge,multiplicity", [("rhf", 0, 1), ("uhf", 1, 2)])
def test_typed_plan_reaches_exact_target_without_fabricating_accuracy(
    fitted: bool, method: str, charge: int, multiplicity: int
) -> None:
    source, target = calculators(method=method, fitted=fitted)
    problem = TargetProblem.from_calculator(
        target, ATOMS, charge=charge, multiplicity=multiplicity
    )
    plan = make_deterministic_hf_plan(
        problem,
        source,
        target,
        ATOMS,
        charge=charge,
        multiplicity=multiplicity,
        budget=ProgressiveBudget(
            maximum_source_iterations=20,
            maximum_total_iterations=120,
            maximum_estimated_cost_units=5.0,
        ),
        source_estimated_cost_units=1.0,
        target_estimated_cost_units=4.0,
    )
    run = run_progressive_hf(
        plan,
        source,
        target,
        ATOMS,
        charge=charge,
        multiplicity=multiplicity,
    )
    assert run.target.converged and run.target.restart_origin == "basis_projection"
    if hasattr(target._library, "generativeqc_progressive_hf_execute_v1"):
        assert run.diagnostics["execution_owner"] == "native-v3-cpu"
    elif method == "rhf" and hasattr(
        target._library, "generativeqc_progressive_hf_run_v2"
    ):
        assert run.diagnostics["execution_owner"] == "native-v2-0"
    assert run.verification.target_established
    assert run.verification.status == "unverified"
    assert run.verification.accuracy_status == "unverified"
    assert run.verification.physical_residual_source == "fixed_density_target_audit"
    assert run.verification.physical_residual_max is not None
    assert run.verification.actual_model_identity == problem.model.identity
    assert run.verification.actual_provider_identity == problem.provider_identity
    assert run.verification.physical_residual_rms is not None
    assert (
        run.verification.physical_residual_rms
        <= run.verification.physical_residual_tolerance
    )
    assert run.diagnostics["projection"]["status"] == "accepted"
    assert run.diagnostics["physical_residual_audit"]["maximum_commutator"] < 1e-10
    timed_parts = (
        "source_setup_seconds",
        "source_execution_seconds",
        "projection_seconds",
        "target_setup_seconds",
        "target_execution_seconds",
        "final_verification_seconds",
        "cleanup_seconds",
    )
    assert all(run.diagnostics[name] >= 0 for name in timed_parts)
    assert run.diagnostics["total_seconds"] >= sum(
        run.diagnostics[name] for name in timed_parts
    )
    assert run.target_density is not None and not run.target_density.flags.writeable


@pytest.mark.parametrize("fitted", [False, True])
@pytest.mark.parametrize("method,charge,multiplicity", [("rhf", 0, 1), ("uhf", 1, 2)])
def test_native_schedule_target_energy_and_forces_against_pyscf(
    fitted: bool,
    method: str,
    charge: int,
    multiplicity: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Qualify physical target observables, independently of callback routing."""
    import numpy as np

    pyscf = pytest.importorskip("pyscf")
    from generativeqc import progressive
    from generativeqc import progressive_controller as controller

    def forbidden_audit(*args: object, **kwargs: object) -> None:
        raise AssertionError("native progressive endpoint used Python physical audit")

    monkeypatch.setattr(
        controller, "_audit_target_physical_residual_python", forbidden_audit
    )

    def forbidden_policy(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("native progressive endpoint used Python final acceptance")

    monkeypatch.setattr(
        controller, "_finalize_hf_verification_python", forbidden_policy
    )
    monkeypatch.setattr(progressive, "_initialize_from_compatibility", forbidden_policy)
    from generativeqc import _hf_plan_native

    monkeypatch.setattr(_hf_plan_native, "_compatibility_failures", forbidden_policy)
    source, target = calculators(method=method, fitted=fitted, seedless=True)
    problem = TargetProblem.from_calculator(
        target, ATOMS, charge=charge, multiplicity=multiplicity
    )
    plan = make_deterministic_hf_plan(
        problem,
        source,
        target,
        ATOMS,
        charge=charge,
        multiplicity=multiplicity,
    )
    if hasattr(target._library, "generativeqc_progressive_hf_execute_v1"):
        from generativeqc.batch import PreparedBatch

        def forbidden_stage(*args: Any, **kwargs: Any) -> None:
            raise AssertionError(
                "native-v3 progressive HF invoked Python stage orchestration"
            )

        monkeypatch.setattr(source, "prepare_batch", forbidden_stage)
        monkeypatch.setattr(target, "prepare_batch", forbidden_stage)
        monkeypatch.setattr(PreparedBatch, "execute", forbidden_stage)
        monkeypatch.setattr(controller, "initialize_from", forbidden_stage)
        monkeypatch.setattr(controller, "_retained_density", forbidden_stage)
    result = run_progressive_hf(
        plan, source, target, ATOMS, charge=charge, multiplicity=multiplicity
    )
    execution_owner = result.diagnostics["execution_owner"]
    if hasattr(target._library, "generativeqc_progressive_hf_execute_v1"):
        expected_owner = "native-v3-cpu"
    elif hasattr(target._library, "generativeqc_progressive_hf_run_v2"):
        expected_owner = "native-v2-1" if fitted else "native-v2-paired"
    else:
        expected_owner = "native-v1"
    assert execution_owner == expected_owner
    assert result.verification.target_established
    molecule = pyscf.gto.M(
        atom=ATOMS,
        basis="def2-svp",
        unit="Bohr",
        cart=True,
        charge=charge,
        spin=multiplicity - 1,
        verbose=0,
    )
    reference = pyscf.scf.RHF(molecule) if method == "rhf" else pyscf.scf.UHF(molecule)
    if fitted:
        reference = reference.density_fit(auxbasis="def2-svp")
    reference.conv_tol = 1.0e-12
    reference.conv_tol_grad = 1.0e-10
    reference.max_cycle = 100
    reference.kernel()
    assert reference.converged
    assert result.target.energy == pytest.approx(reference.e_tot, abs=1.0e-8)
    np.testing.assert_allclose(
        result.target.forces, -reference.nuc_grad_method().kernel(), atol=1.0e-6, rtol=0
    )


def test_failed_source_falls_back_to_cold_exact_target() -> None:
    source, target = calculators(source_iterations=1)
    problem = TargetProblem.from_calculator(target, ATOMS)
    plan = make_deterministic_hf_plan(
        problem,
        source,
        target,
        ATOMS,
        budget=ProgressiveBudget(
            maximum_source_iterations=1,
            maximum_total_iterations=101,
        ),
    )
    run = run_progressive_hf(plan, source, target, ATOMS)
    assert not run.source.succeeded
    assert run.executions[0].transfer_status == "skipped_failed_source"
    assert run.target.converged and run.target.restart_origin == "cold"
    assert run.verification.target_established


def test_missing_execution_protocol_refuses_before_preparing_either_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source, target = calculators()
    problem = TargetProblem.from_calculator(target, ATOMS)
    plan = make_deterministic_hf_plan(problem, source, target, ATOMS)
    selected = target._library

    class OlderLibrary:
        def __getattr__(self, name: str) -> object:
            if name in {
                "generativeqc_progressive_hf_execute_v1",
                "generativeqc_progressive_hf_run_v1",
                "generativeqc_progressive_hf_run_v2",
            }:
                raise AttributeError(name)
            return getattr(selected, name)

    def forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail("missing native scheduler opened a prepared context")

    monkeypatch.setattr(target, "_library", OlderLibrary())
    monkeypatch.setattr(source, "prepare_batch", forbidden)
    monkeypatch.setattr(target, "prepare_batch", forbidden)
    with pytest.raises(
        RuntimeError, match="lacks the progressive HF execution protocol"
    ):
        run_progressive_hf(plan, source, target, ATOMS)


def test_nonconverged_target_never_exports_density_or_audit() -> None:
    source, target = calculators()
    target._max_iterations = 1
    problem = TargetProblem.from_calculator(target, ATOMS)
    plan = make_deterministic_hf_plan(problem, source, target, ATOMS)
    result = run_progressive_hf(plan, source, target, ATOMS)
    assert not result.target.succeeded
    assert not result.target.converged
    assert result.target_density is None
    assert not result.verification.target_established
    assert result.diagnostics["physical_residual_audit"]["status"] == "unavailable"


def test_projection_memory_budget_rejection_falls_back_to_target() -> None:
    source, target = calculators()
    problem = TargetProblem.from_calculator(target, ATOMS)
    plan = make_deterministic_hf_plan(
        problem,
        source,
        target,
        ATOMS,
        budget=ProgressiveBudget(
            maximum_source_iterations=20,
            maximum_total_iterations=120,
            maximum_host_bytes=1,
        ),
    )
    run = run_progressive_hf(plan, source, target, ATOMS)
    assert run.source.succeeded
    assert run.executions[0].transfer_status == "rejected"
    assert "maximum_host_bytes" in run.diagnostics["projection"]["reason"]
    assert run.target.converged and run.target.restart_origin == "cold"
    assert run.verification.target_established


@pytest.mark.parametrize("fitted", [False, True])
@pytest.mark.parametrize("provider_limit", [False, True])
def test_verification_budget_rejects_before_fock_rebuild(
    fitted: bool, provider_limit: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    import generativeqc.progressive_controller as controller

    source, target = calculators(fitted=fitted)
    problem = TargetProblem.from_calculator(target, ATOMS)
    # The provider alone fits its own peak, but the additional audit buffers
    # must also fit. This exercises real planning, not only the one-byte guard.
    limit = (
        target.estimate_resources([ATOMS]).peak_bytes["host"] if provider_limit else 1
    )
    plan = make_deterministic_hf_plan(
        problem,
        source,
        target,
        ATOMS,
        budget=ProgressiveBudget(maximum_verification_host_bytes=limit),
    )

    def forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail("verification Fock rebuilt despite exhausted workspace budget")

    monkeypatch.setattr(controller, "FockPlan", forbidden)
    run = run_progressive_hf(plan, source, target, ATOMS)
    assert run.target.converged
    assert run.verification.status == "budget_exhausted"
    assert not run.verification.target_established
    assert not run.succeeded
    assert run.diagnostics["physical_residual_audit"]["status"] == "unavailable"
    assert "budget" in run.diagnostics["physical_residual_audit"]["reason"]


def test_default_auto_guess_and_projected_singlepoint_use_native_controller(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Built-in progressive HF with default initial_guess='auto' uses native-v3."""
    from generativeqc import progressive
    from generativeqc import progressive_controller as controller
    from generativeqc.batch import PreparedBatch

    source, target = calculators(method="rhf", fitted=False, seedless=False)
    if not hasattr(target._library, "generativeqc_progressive_hf_execute_v1"):
        pytest.skip("requires generativeqc_progressive_hf_execute_v1")
    problem = TargetProblem.from_calculator(target, ATOMS)
    plan = make_deterministic_hf_plan(problem, source, target, ATOMS)

    def forbidden(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("built-in progressive HF invoked Python stage loop")

    monkeypatch.setattr(source, "prepare_batch", forbidden)
    monkeypatch.setattr(target, "prepare_batch", forbidden)
    monkeypatch.setattr(PreparedBatch, "execute", forbidden)
    monkeypatch.setattr(controller, "initialize_from", forbidden)
    monkeypatch.setattr(controller, "_retained_density", forbidden)
    monkeypatch.setattr(controller, "_audit_target_physical_residual_python", forbidden)
    monkeypatch.setattr(progressive, "initialize_from", forbidden)
    monkeypatch.setattr(progressive, "_retained_density", forbidden)

    run = run_progressive_hf(plan, source, target, ATOMS)
    assert run.diagnostics["execution_owner"] == "native-v3-cpu"
    assert run.target.converged and run.target.restart_origin == "basis_projection"
    assert run.verification.target_established
    assert run.diagnostics["physical_residual_audit"]["maximum_commutator"] < 1e-10

    projected = progressive.projected_singlepoint(target, source, ATOMS)
    assert projected.target.converged
    assert projected.target.restart_origin == "basis_projection"
    assert projected.target.energy == pytest.approx(run.target.energy, abs=1e-11)


def test_ecp_progressive_hf_runs_native_ecp_physical_audit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Scalar ECP enforces all-electron ResolvedModel, runs projected_singlepoint
    natively (cold fallback), and audits the retained ECP density natively."""
    import ctypes as ct

    import numpy as np
    from generativeqc import _hf_physical_native as audit_native
    from generativeqc import _native, progressive
    from generativeqc.batch import PreparedBatch
    from test_ecp import fixture as ecp_fixture

    pyscf = pytest.importorskip("pyscf")
    atoms, basis, molecule = ecp_fixture()
    source = Calculator(
        basis=basis,
        method="rhf",
        basis_representation="spherical",
        initial_guess=None,
        max_iterations=25,
        energy_tolerance=1.0e-7,
        density_tolerance=1.0e-6,
    )
    target = Calculator(
        basis=basis,
        method="rhf",
        basis_representation="spherical",
        initial_guess=None,
        max_iterations=100,
        energy_tolerance=1.0e-12,
        density_tolerance=1.0e-10,
        screening_tolerance=1.0e-14,
    )
    if not hasattr(target._library, "generativeqc_progressive_hf_execute_v1"):
        pytest.skip("requires generativeqc_progressive_hf_execute_v1")
    with pytest.raises(NotImplementedError, match="ECP accuracy model"):
        TargetProblem.from_calculator(
            target,
            atoms,
            accuracy=TargetAccuracy(
                (ObservableTarget("energy", "absolute", "Eh", absolute=1.0e-8),)
            ),
        )

    def forbidden(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("ECP projected_singlepoint invoked Python stage loop")

    monkeypatch.setattr(source, "prepare_batch", forbidden)
    monkeypatch.setattr(target, "prepare_batch", forbidden)
    monkeypatch.setattr(PreparedBatch, "execute", forbidden)

    run = progressive.projected_singlepoint(target, source, atoms)
    assert run.diagnostics["status"] == "rejected"
    assert run.target.converged and run.target.restart_origin == "cold"

    reference = pyscf.scf.RHF(molecule)
    reference.conv_tol = 1.0e-12
    reference.conv_tol_grad = 1.0e-10
    reference.max_cycle = 100
    reference.kernel()
    assert reference.converged
    np.testing.assert_allclose(run.target.energy, reference.e_tot, atol=1.0e-8, rtol=0)

    # Verify the native CPU physical residual audit handles the scalar ECP density.
    library = target._library
    assert audit_native._bind(library)
    context, system = ct.c_void_p(), ct.c_void_p()
    _native.check(
        library,
        library.generativeqc_context_create(
            ct.byref(target._context_descriptor()), ct.byref(context)
        ),
    )
    try:
        from generativeqc import Atom

        native_atoms = tuple(Atom.from_value(a) for a in atoms)
        system = target._create_native_system(context, native_atoms, 0, 1)
        controls = audit_native._Controls(
            ct.sizeof(audit_native._Controls),
            _native.ABI_VERSION,
            0,
            0,
            target._diis_history,
            0,
            1 << 30,
            target._screening_tolerance,
            target._density_fitting_relative_threshold,
        )
        capacity = audit_native._Capacity(
            ct.sizeof(audit_native._Capacity), _native.ABI_VERSION
        )
        assert (
            library.generativeqc_hf_physical_audit_cpu_query_v1(
                system, None, ct.byref(controls), ct.byref(capacity)
            )
            == 0
        )
        density = np.array(run.target_density, dtype=np.float64, order="C", copy=True)
        overlap = np.empty(capacity.overlap_count, dtype=np.float64)
        output = audit_native._Result(
            ct.sizeof(audit_native._Result),
            _native.ABI_VERSION,
            overlap.ctypes.data_as(ct.POINTER(ct.c_double)),
            overlap.size,
        )
        assert (
            library.generativeqc_hf_physical_audit_cpu_v1(
                context,
                system,
                None,
                ct.byref(controls),
                density.ctypes.data_as(ct.POINTER(ct.c_double)),
                density.size,
                run.target.energy,
                ct.byref(output),
            )
            == 0
        )
        assert output.fock_builds == 1
        assert output.maximum_commutator < 1.0e-8
        assert output.energy_difference < 1.0e-8
        np.testing.assert_allclose(output.energy, reference.e_tot, atol=1.0e-8, rtol=0)
    finally:
        if system.value:
            library.generativeqc_system_destroy(system)
        if context.value:
            library.generativeqc_context_destroy(context)


def test_cuda_progressive_hf_executes_natively(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When CUDA is available, CUDA progressive HF executes and audits natively."""
    from generativeqc import progressive_controller as controller
    from generativeqc.batch import PreparedBatch

    source = Calculator(
        basis="sto-3g",
        method="rhf",
        device="cuda",
        initial_guess=None,
        max_iterations=25,
        energy_tolerance=1.0e-7,
        density_tolerance=1.0e-6,
    )
    target = Calculator(
        basis="def2-svp",
        method="rhf",
        device="cuda",
        initial_guess=None,
        max_iterations=100,
        energy_tolerance=1.0e-12,
        density_tolerance=1.0e-10,
        screening_tolerance=1.0e-14,
        target_accuracy=ACCURACY,
    )
    try:
        cold = target.singlepoint(ATOMS)
    except (NotImplementedError, RuntimeError):
        pytest.skip("CUDA runtime unavailable")
    if not hasattr(target._library, "generativeqc_progressive_hf_execute_v1"):
        pytest.skip("requires generativeqc_progressive_hf_execute_v1")
    problem = TargetProblem.from_calculator(target, ATOMS)
    plan = make_deterministic_hf_plan(problem, source, target, ATOMS)

    def forbidden(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("CUDA progressive HF invoked Python stage/audit loop")

    monkeypatch.setattr(source, "prepare_batch", forbidden)
    monkeypatch.setattr(target, "prepare_batch", forbidden)
    monkeypatch.setattr(PreparedBatch, "execute", forbidden)
    monkeypatch.setattr(controller, "_audit_target_physical_residual_python", forbidden)

    run = run_progressive_hf(plan, source, target, ATOMS)
    assert run.diagnostics["execution_owner"] == "native-v3-cuda"
    assert run.target.converged and run.target.restart_origin == "basis_projection"
    assert run.verification.target_established
    assert run.diagnostics["physical_residual_audit"]["maximum_commutator"] < 1e-9
    assert run.target.energy == pytest.approx(cold.energy, abs=1.0e-9)
