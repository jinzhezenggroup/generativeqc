"""Mixed-J planning must budget both nonlinear stages without using a GPU."""

import json
import typing
from types import SimpleNamespace

import pytest
from conftest import cuda_force_limits_query
from generativeqc import Calculator, KsOptions, _native, resources_ks

H2 = [(1, (0.0, 0.0, -0.7)), (1, (0.0, 0.0, 0.7))]


def _inventory_library(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Compose stubbed device leaves with the GPU-independent native fleet ABI."""
    cpu_library = _native.load_library(device="cpu")
    library = SimpleNamespace(
        generativeqc_method_from_name=cpu_library.generativeqc_method_from_name,
        generativeqc_ks_catalog_plan_v1=cpu_library.generativeqc_ks_catalog_plan_v1,
        generativeqc_ks_resource_inventory_version_v1=lambda: 1,
        generativeqc_ks_options_version=lambda: 1,
        generativeqc_resource_ks_cuda_force_limits_v1=cuda_force_limits_query,
        generativeqc_resource_ks_cuda_host_fleet_v1=(
            cpu_library.generativeqc_resource_ks_cuda_host_fleet_v1
        ),
        generativeqc_resource_ks_cuda_fleet_v1=(
            cpu_library.generativeqc_resource_ks_cuda_fleet_v1
        ),
    )
    monkeypatch.setattr(resources_ks, "_cuda_library_identity", lambda _: {})
    monkeypatch.setattr(
        resources_ks,
        "_cuda_leaf_inventory",
        lambda *args, **kwargs: {
            "state": 8,
            "xc": 8,
            "coulomb": 8,
            "quadrature_setup": 16,
            "matrix_provider": 0,
            "ecp_workspace": 0,
        },
    )
    return library


@pytest.mark.parametrize("iterations", [0, 1, 37, 100])
def test_cuda_auto_history_and_resource_identity_include_refinement(
    monkeypatch: pytest.MonkeyPatch, iterations: int
) -> None:
    library = _inventory_library(monkeypatch)
    arguments = {"backend": "cuda", "library": library, "max_iterations": iterations}
    strict = resources_ks.ks_resource_request([H2], precision="fp64", **arguments)
    automatic = resources_ks.ks_resource_request([H2], precision="auto", **arguments)
    assert automatic.identity != strict.identity
    assert (
        strict.identity == resources_ks.ks_resource_request([H2], **arguments).identity
    )
    count = iterations or 100
    for request, expected in ((strict, count), (automatic, 2 * count + 4)):
        decisions = dict(request.candidates[0].decisions)
        inventory = json.loads(decisions["item_host_inventory"])
        assert inventory[0]["history"] == 256 * expected


def test_cuda_retained_force_owner_coexists_with_next_setup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from generativeqc_compiler.common.resources import ResourceBudget, plan_resources

    library = _inventory_library(monkeypatch)
    mib = 1 << 20
    monkeypatch.setattr(
        resources_ks,
        "_cuda_leaf_inventory",
        lambda *args, **kwargs: {
            "state": 8 * mib,
            "xc": 8 * mib,
            "coulomb": 8 * mib,
            "quadrature_setup": (320 - 8) * mib,
            "matrix_provider": 0,
            "ecp_workspace": 0,
        },
    )
    request = resources_ks.ks_resource_request([H2], backend="cuda", library=library)
    plan = plan_resources(
        [request], ResourceBudget(device_bytes=(320 + 512) * mib)
    ).require_feasible()
    assert plan.peak_bytes["device"] == (320 + 512) * mib
    by_name = {estimate.name: estimate for estimate in plan.estimates}
    assert "serialized KS transient device phase peak" in by_name
    assert "KS one-electron setup excess over retired owner" not in by_name
    force = by_name["serialized generated KS force device staging cap"]
    assert force.bytes == 512 * mib and force.kind == "persistent"


def test_calculator_forwards_mixed_policy_to_ks_capacity_planner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # This test mutates a CPU facade into mixed CUDA after construction, so
    # avoid retaining the CPU constructor's automatic MINAO candidate.
    calculator = Calculator(method="pbe-rks", initial_guess=None)
    calculator._device_name = "cuda"
    calculator._precision_mode = _native.PRECISION_AUTO
    captured = {}
    sentinel = object()

    def capture(systems: typing.Any, **kwargs: typing.Any) -> object:
        captured.update(kwargs)
        return sentinel

    monkeypatch.setattr(resources_ks, "ks_resource_request", capture)
    assert calculator._resource_request([H2]) is sentinel
    assert captured["precision"] == "auto"


def test_cpu_auto_capacity_is_not_advertised() -> None:
    with pytest.raises(NotImplementedError, match="CUDA"):
        resources_ks.ks_resource_request([H2], backend="cpu", precision="auto")


def test_cuda_host_unfused_resource_plan_moves_xc_out_of_device_arena(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    library = _inventory_library(monkeypatch)
    fused = resources_ks.ks_resource_request([H2], backend="cuda", library=library)
    unfused = resources_ks.ks_resource_request(
        [H2],
        backend="cuda",
        library=library,
        ks_options=KsOptions(xc_schedule="host_unfused"),
    )
    fused_decisions = dict(fused.candidates[0].decisions)
    unfused_decisions = dict(unfused.candidates[0].decisions)
    fused_device = json.loads(fused_decisions["item_device_inventory"])[0]
    unfused_device = json.loads(unfused_decisions["item_device_inventory"])[0]
    fused_host = json.loads(fused_decisions["item_host_inventory"])[0]
    unfused_host = json.loads(unfused_decisions["item_host_inventory"])[0]

    assert fused.identity != unfused.identity
    assert fused_device["xc"] == 8
    assert unfused_device["xc"] == 0
    assert fused_host["xc_schedule_staging"] == 0
    assert unfused_host["xc_schedule_staging"] > 0
    assert unfused_host["scf_workspace"] > fused_host["scf_workspace"]


@pytest.mark.parametrize("method", ("uhf", "pbe-uks"))
def test_estimate_resources_materializes_one_shot_charge_spin_inputs(
    method: str,
) -> None:
    calculator = Calculator(method=method)
    systems = (H2, H2)
    expected = calculator.estimate_resources(
        systems, charges=(0, 1), multiplicities=(1, 2)
    )
    observed = calculator.estimate_resources(
        systems, charges=iter((0, 1)), multiplicities=iter((1, 2))
    )
    assert observed.to_dict() == expected.to_dict()
    default = calculator.estimate_resources(systems)
    assert observed.identity != default.identity


@pytest.mark.parametrize("precision", ["fp32", "mixed", False, None])
def test_unknown_ks_precision_rejected(precision: typing.Any) -> None:
    with pytest.raises(ValueError, match="precision"):
        resources_ks.ks_resource_request([H2], precision=precision)


def test_cuda_retained_force_host_arena_is_not_merged_into_scf_workspace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from generativeqc_compiler.common.resources import ResourceBudget, plan_resources

    library = _inventory_library(monkeypatch)
    original = resources_ks._native_host_fleet_inventory
    mib = 1 << 20

    def inventory(*args: typing.Any, **kwargs: typing.Any) -> typing.Any:
        """Make transient workspace exceed the retained force cap without a large system."""
        return original(*args, **{**kwargs, "workspace_floor": 320 * mib})

    monkeypatch.setattr(resources_ks, "_native_host_fleet_inventory", inventory)
    request = resources_ks.ks_resource_request([H2], backend="cuda", library=library)
    plan = plan_resources([request], ResourceBudget()).require_feasible()
    by_name = {estimate.name: estimate for estimate in plan.estimates}
    assert by_name["serialized KS transient host phase peak"].bytes == 320 * mib
    force = by_name["serialized generated KS force host staging cap"]
    assert force.bytes == 256 * mib and force.kind == "persistent"


@pytest.mark.parametrize("atoms,force_mib", [(48, 512), (96, 1024), (120, 1024)])
def test_large_direct_force_cap_coexists_with_ragged_fleet(
    monkeypatch: pytest.MonkeyPatch, atoms: int, force_mib: int
) -> None:
    """A larger retained force arena cannot be lent to either fleet member."""
    from generativeqc_compiler.common.resources import ResourceBudget, plan_resources

    library = _inventory_library(monkeypatch)
    molecule = [(1, (float(i), 0.0, 0.0)) for i in range(atoms)]
    request = resources_ks.ks_resource_request(
        [H2, molecule], backend="cuda", library=library
    )
    unrestricted = plan_resources([request], ResourceBudget()).require_feasible()
    by_name = {estimate.name: estimate for estimate in unrestricted.estimates}
    assert (
        by_name["serialized generated KS force device staging cap"].bytes
        == force_mib << 20
    )
    assert (
        by_name["serialized generated KS force host staging cap"].bytes
        == force_mib << 19
    )
    peak = unrestricted.peak_bytes["device"]
    plan_resources([request], ResourceBudget(device_bytes=peak)).require_feasible()
    with pytest.raises(MemoryError, match="no supported plan fits"):
        plan_resources(
            [request], ResourceBudget(device_bytes=peak - 1)
        ).require_feasible()


@pytest.mark.parametrize("atoms", [2, 96, 120])
def test_automatic_cuda_energy_does_not_reserve_unavailable_force_arenas(
    monkeypatch: pytest.MonkeyPatch, atoms: int
) -> None:
    """Automatic energy-only owners cannot retain generated force scratch."""
    from generativeqc_compiler.common.resources import ResourceBudget, plan_resources

    library = _inventory_library(monkeypatch)
    original = resources_ks._native_host_fleet_inventory
    allowances = []

    def inventory(*args: typing.Any, **kwargs: typing.Any) -> typing.Any:
        allowances.append(kwargs["retained_allowance"])
        return original(*args, **kwargs)

    monkeypatch.setattr(resources_ks, "_native_host_fleet_inventory", inventory)
    molecule = [(1, (float(i), 0.0, 0.0)) for i in range(atoms)]
    request = resources_ks.ks_resource_request(
        [H2, molecule], method="libxc:GGA_C_AM05", backend="cuda", library=library
    )
    assert request.identity.observables == ("energy",)
    controls = json.loads(request.identity.schedule)
    assert controls["generated_force_host_cap"] == 0
    assert controls["generated_force_device_cap"] == 0
    assert allowances == [resources_ks.SNAPSHOT_GRID_CACHE_BYTES]
    plan = plan_resources([request], ResourceBudget()).require_feasible()
    by_name = {estimate.name: estimate for estimate in plan.estimates}
    assert by_name["serialized generated KS force host staging cap"].bytes == 0
    assert "serialized generated KS force device staging cap" not in by_name
    plan_resources(
        [request],
        ResourceBudget(
            host_bytes=plan.peak_bytes["host"], device_bytes=plan.peak_bytes["device"]
        ),
    ).require_feasible()
    unsupported = resources_ks.ks_resource_request(
        [H2, molecule],
        method="libxc:GGA_C_AM05",
        backend="cuda",
        library=library,
        include_forces=True,
    )
    assert unsupported.identity.observables == ("energy", "forces")
    assert unsupported.candidates == ()
    assert (
        "require a packaged native stationary profile" in unsupported.unsupported_reason
    )
    unsupported_plan = plan_resources([unsupported], ResourceBudget())
    assert unsupported_plan.status == "unsupported"
    with pytest.raises(NotImplementedError, match="packaged native stationary profile"):
        unsupported_plan.require_feasible()
