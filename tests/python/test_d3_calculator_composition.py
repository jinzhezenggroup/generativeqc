"""Calculator-level electronic + D3(BJ) composition gates for #492."""

import typing
from dataclasses import replace

import numpy as np
import pytest
from generativeqc import Calculator, GridSpec, KsOptions
from generativeqc.dispersion import evaluate_d3_correction
from generativeqc_compiler.common.resources import ResourceBudget
from generativeqc_compiler.method import DispersionCorrectionPrimitive, resolve_method

H2 = [("H", (0.0, 0.0, -0.7)), ("H", (0.0, 0.0, 0.7))]
WATER = [
    ("O", (0.1, -0.1, 0.2)),
    ("H", (1.5, 0.3, 0.4)),
    ("H", (-0.5, 1.4, 0.1)),
]
GRID = GridSpec(radial_points=12, angular_polar=4, angular_azimuth=8)


def _numbers_and_coordinates(atoms: typing.Any) -> tuple[list[int], np.ndarray]:
    from generativeqc.calculator import Atom

    normalized = tuple(Atom.from_value(atom) for atom in atoms)
    return (
        [atom.atomic_number for atom in normalized],
        np.asarray([atom.position for atom in normalized], dtype=np.float64),
    )


def _electronic(graph: typing.Any) -> typing.Any:
    return replace(
        graph,
        identifier=f"{graph.identifier}/electronic",
        primitives=tuple(
            primitive
            for primitive in graph.primitives
            if not isinstance(primitive, DispersionCorrectionPrimitive)
        ),
    )


def test_pbe_methodir_singlepoint_composes_energy_and_force_once() -> None:
    # Retain the bounded ECP fixture to cover correction composition on that
    # electronic owner as well as the all-electron PBE0 case below.
    from test_ecp import fixture

    atoms, basis, _ = fixture(representation="cartesian")
    graph = resolve_method("PBE-D3(BJ)", spin="unpolarized")
    plain = Calculator(
        method="pbe-rks",
        basis=basis,
        ks_options=KsOptions(grid=GRID),
        max_iterations=200,
    ).singlepoint(atoms, properties=("energy", "forces"))
    corrected_calculator = Calculator(
        method=graph,
        basis=basis,
        ks_options=KsOptions(grid=GRID),
        max_iterations=200,
    )
    corrected = corrected_calculator.singlepoint(atoms, properties=("energy", "forces"))
    numbers, coordinates = _numbers_and_coordinates(atoms)
    d3 = evaluate_d3_correction(graph, numbers, coordinates)

    assert corrected_calculator.method_ir == graph
    assert corrected_calculator.ks_options.method_ir == _electronic(graph)
    assert corrected.dispersion is not None
    assert corrected.dispersion.energy == pytest.approx(d3.energy, abs=2e-15)
    assert corrected.energy == pytest.approx(plain.energy + d3.energy, abs=2e-12)
    np.testing.assert_allclose(
        corrected.forces,
        plain.forces - d3.gradient,
        atol=3e-10,
        rtol=0.0,
    )


def test_pbe0_methodir_composes_energy_and_force_without_named_execution_branch() -> (
    None
):
    graph = resolve_method("PBE0-D3(BJ)", spin="unpolarized")
    plain = Calculator(
        method="pbe0-rks", ks_options=KsOptions(grid=GRID), max_iterations=200
    ).singlepoint(H2, properties=("energy", "forces"))
    corrected = Calculator(
        method=graph, ks_options=KsOptions(grid=GRID), max_iterations=200
    ).singlepoint(H2, properties=("energy", "forces"))
    numbers, coordinates = _numbers_and_coordinates(H2)
    d3 = evaluate_d3_correction(graph, numbers, coordinates)

    assert corrected.dispersion is not None
    assert corrected.energy == pytest.approx(plain.energy + d3.energy, abs=2e-12)

    np.testing.assert_allclose(
        corrected.forces, plain.forces - d3.gradient, atol=3e-10, rtol=0.0
    )


def test_existing_native_selector_can_bind_full_d3_composition() -> None:
    graph = resolve_method("PBE-D3(BJ)", spin="unpolarized")
    calculator = Calculator(
        method="pbe-rks",
        ks_options=KsOptions(composition=graph, grid=GRID),
        max_iterations=200,
    )
    assert calculator.method_ir == graph
    assert not any(
        isinstance(node, DispersionCorrectionPrimitive)
        for node in calculator.ks_options.method_ir.primitives
    )


@pytest.mark.parametrize("device", ("cpu", "cuda"))
@pytest.mark.parametrize("fitted", (False, True))
@pytest.mark.parametrize("spin", (0, 1))
@pytest.mark.parametrize(
    "selector,identifier",
    (
        ("pbe-d3(0)", "PBE-D3(0)"),
        ("pbe-d3(bj)", "PBE-D3(BJ)"),
        ("pbe-d3(bj)-atm", "PBE-D3(BJ)-ATM"),
        ("pbe0-d3(0)", "PBE0-D3(0)"),
        ("pbe0-d3(bj)", "PBE0-D3(BJ)"),
    ),
)
def test_d3_string_selects_the_same_prepared_native_owner(
    device: str,
    fitted: bool,
    spin: int,
    selector: str,
    identifier: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Named discovery preserves the already-qualified complete D3 graph.

    Scalar/gradient oracle coverage remains in the D3 reference/production
    suites. This gate checks public selection, native ownership and replay,
    rather than treating two Python composition paths as independent science.
    """
    from test_r1_native_forces import forbid_python_force, require_backend

    require_backend(device)
    forbid_python_force(monkeypatch)
    graph = resolve_method(identifier, spin="polarized" if spin else "unpolarized")
    controls = {
        "device": device,
        "density_fitting": device if fitted else "none",
        "ks_options": KsOptions(grid=GRID),
        "max_iterations": 200,
        "energy_tolerance": 1e-12,
        "density_tolerance": 1e-10,
    }
    calculator = Calculator(method=f"{selector}-{'uks' if spin else 'rks'}", **controls)
    reference = Calculator(method=graph, **controls)
    assert calculator.method_ir == graph
    assert calculator.ks_options.method_ir == _electronic(graph)
    moved = np.asarray([position for _, position in WATER])
    moved[1, 2] += 0.02
    with (
        calculator.prepare_batch(
            [WATER], charges=[spin], multiplicities=[spin + 1]
        ) as batch,
        reference.prepare_batch(
            [WATER], charges=[spin], multiplicities=[spin + 1]
        ) as expected,
    ):
        assert batch._native_dft_force_eligible(0)
        assert batch._native_dispersion is not None
        for coordinates in (None, None, [moved]):
            actual = batch.execute(
                coordinates, strict=True, properties=("energy", "forces")
            ).items[0]
            wanted = expected.execute(
                coordinates, strict=True, properties=("energy", "forces")
            ).items[0]
            assert actual.energy == pytest.approx(wanted.energy, abs=2e-9)
            np.testing.assert_allclose(actual.forces, wanted.forces, atol=2e-7, rtol=0)
            assert actual.dispersion is not None
            assert actual.dispersion.backend == device
        energy_only = batch.execute(strict=True, properties=("energy",)).items[0]
        assert energy_only.forces is None


def test_composed_ragged_replay_preserves_per_item_failure_boundary() -> None:
    graph = resolve_method("PBE-D3(BJ)", spin="unpolarized")
    corrected = Calculator(
        method=graph, ks_options=KsOptions(grid=GRID), max_iterations=200
    )
    plain = Calculator(
        method="pbe-rks", ks_options=KsOptions(grid=GRID), max_iterations=200
    )
    moved = np.asarray([position for _, position in H2], dtype=np.float64)
    moved[1, 2] += 0.07
    malformed_water = np.zeros((2, 3), dtype=np.float64)

    with corrected.prepare_batch([H2, WATER], warm_start=False) as batch:
        result = batch.execute(
            [moved, malformed_water], strict=False, properties=("energy",)
        )
        diagnostic = batch.dispersion_diagnostic
    with plain.prepare_batch([H2], warm_start=False) as plain_batch:
        electronic = plain_batch.execute(
            [moved], strict=True, properties=("energy",)
        ).items[0]
    numbers, _ = _numbers_and_coordinates(H2)
    d3 = evaluate_d3_correction(graph, numbers, moved)

    assert result.items[0].succeeded
    assert not result.items[1].succeeded
    assert result.items[0].energy == pytest.approx(
        electronic.energy + d3.energy, abs=2e-12
    )
    assert result.items[0].dispersion is not None
    assert diagnostic.method_ir_identity == graph.identity
    assert diagnostic.system_count == 2


def test_global_resource_plan_includes_composed_d3_owner() -> None:
    graph = resolve_method("PBE-D3(BJ)", spin="unpolarized")
    calculator = Calculator(method=graph, ks_options=KsOptions(grid=GRID))
    plan = calculator.estimate_resources([H2]).require_feasible()

    assert {request.name for request in plan.requests} == {"ks", "d3"}
    assert dict(plan.selections)["d3"] == "cpu-d3-resident"
    d3_request = next(request for request in plan.requests if request.name == "d3")
    d3_candidate = next(
        candidate
        for candidate in d3_request.candidates
        if candidate.name == dict(plan.selections)["d3"]
    )
    planned = dict(d3_candidate.decisions)

    with calculator.prepare_batch([H2], warm_start=False, resource_plan=plan) as batch:
        diagnostic = batch.dispersion_diagnostic

    assert diagnostic.plan_host_bytes == int(planned["plan_host_bytes"])
    assert diagnostic.execution_host_bytes == int(planned["execution_host_bytes"])
    assert diagnostic.device_bytes == int(planned["device_bytes"])
    assert diagnostic.table_bytes == int(planned["table_bytes"])
    assert diagnostic.workspace_bytes == int(planned["workspace_bytes"])


def test_resource_budget_automatically_composes_ks_and_d3_requests() -> None:
    graph = resolve_method("PBE-D3(BJ)", spin="unpolarized")
    calculator = Calculator(
        method=graph,
        ks_options=KsOptions(grid=GRID),
        resource_budget=ResourceBudget(),
    )

    with calculator.prepare_batch([H2], warm_start=False) as batch:
        assert batch.resource_plan is not None
        assert {request.name for request in batch.resource_plan.requests} == {
            "ks",
            "d3",
        }
        assert batch.dispersion_diagnostic is not None


def test_global_resource_budget_rejects_cpu_3c_with_preliminary_guess() -> None:
    graph = resolve_method("R2SCAN-3c", spin="unpolarized")
    with pytest.raises(NotImplementedError, match="explicit Hcore"):
        Calculator(
            method=graph,
            device="cpu",
            initial_guess="auto",
            resource_budget=ResourceBudget(),
        )


def test_d3_local_memory_cap_participates_in_global_plan() -> None:
    graph = resolve_method("PBE-D3(BJ)", spin="unpolarized")
    calculator = Calculator(
        method=graph,
        ks_options=KsOptions(grid=GRID),
        dispersion_memory_budget_bytes=1,
    )
    plan = calculator.estimate_resources([H2])

    assert plan.status == "infeasible"
    assert plan.diagnostic is not None
    assert "dispersion maximum_bytes=1" in plan.diagnostic


def test_d3_reuses_qualified_pbe0_force_owner() -> None:
    graph = resolve_method("PBE0-D3(BJ)", spin="unpolarized")
    calculator = Calculator(method=graph, ks_options=KsOptions(grid=GRID))
    assert "forces" in calculator._capabilities.supported_properties
    assert calculator.ks_options.method_ir == _electronic(graph)
