"""Admission, API routing and budgets for optional CPU KS forces.

Capacity planning uses the native CPU fleet and composition queries. Execution
returns fixed dummy results; this tests control flow, not numerical accuracy.
"""

from __future__ import annotations

import ctypes
import json
import typing
from dataclasses import replace
from fractions import Fraction
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from generativeqc import (
    BasisProvenance,
    BasisSet,
    BasisShell,
    Calculator,
    ElementBasis,
    GridSpec,
    InitialGuessSpec,
    KsOptions,
    ResourceBudget,
    _native,
    resources_native,
)
from generativeqc import batch as batch_module
from generativeqc import calculator as calculator_module
from generativeqc._cpu_force_resources import (
    CPU_FORCE_HOST_CAP,
    cpu_force_inventory,
    qualified_direct_semilocal_context,
)
from generativeqc.batch import PreparedBatch
from generativeqc_compiler.method import (
    MethodSpec,
    original_nonlocal_correlation,
    resolve_method,
)
from test_native_initial_guess_policy import PolicyQuery

from tools.generativeqc_validation.native_registry_stub import (
    install_initial_guess_default_stub,
    install_registry_stub,
)

H2 = [("H", (0.0, 0.0, -0.7)), ("H", (0.0, 0.0, 0.7))]
WATER = [("O", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 1.7)), ("H", (1.6, 0.0, -0.5))]
ENERGY = frozenset({"energy"})
FORCES = frozenset({"energy", "forces"})


@pytest.fixture
def fake_native(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Use native planning without running a native calculation or SCF."""
    native = _native.load_library(device="cpu")
    state = SimpleNamespace(fail=False, force_fail=False, observed=[])

    def available(method: int, output: object) -> int:
        output._obj.value = 1
        return 0

    def handle(*args: object) -> int:
        args[-1]._obj.value = 1
        return 0

    def fill(output: object) -> None:
        output.energy = -1.0
        output.converged = 1
        output.executed_backend = _native.BACKEND_CPU_REFERENCE

    def execute_batch(
        handle: object, inputs: object, count: int, outputs: object, n: int
    ) -> int:
        for output in outputs:
            fill(output)
            if state.fail:
                output.status = _native.STATUS_NUMERICAL_FAILURE
                continue
            if state.force_fail and output.force_count:
                output.status = _native.STATUS_OUT_OF_MEMORY
                continue
            output.status = _native.STATUS_SUCCESS
            for component in range(output.force_count):
                output.forces[component] = 1.0
        return 0

    def execute_calculation(handle: object, output: object) -> int:
        fill(output._obj)
        return 0

    def prepared_ks_properties(handle: object, index: int, output: object) -> int:
        """This stand-in owns energy; the tested force path is compatibility."""
        output._obj.value = _native.PROPERTY_ENERGY
        return 0

    library = SimpleNamespace(
        generativeqc_resource_compose_v1=native.generativeqc_resource_compose_v1,
        generativeqc_resource_ks_cpu_compat_force_inventory_v1=(
            native.generativeqc_resource_ks_cpu_compat_force_inventory_v1
        ),
        generativeqc_method_available=available,
        generativeqc_ks_options_version=Mock(return_value=1),
        generativeqc_ks_resource_inventory_version_v1=Mock(return_value=1),
        generativeqc_resource_ks_cpu_fleet_v1=(
            native.generativeqc_resource_ks_cpu_fleet_v1
        ),
        generativeqc_context_create=handle,
        generativeqc_context_destroy=Mock(return_value=0),
        generativeqc_system_destroy=Mock(return_value=0),
        generativeqc_batch_prepare=handle,
        generativeqc_batch_execute=Mock(side_effect=execute_batch),
        generativeqc_batch_destroy=Mock(return_value=0),
        generativeqc_batch_get_system_count=Mock(return_value=1),
        generativeqc_ks_batch_supported_properties_v1=prepared_ks_properties,
        generativeqc_batch_get_last_fock_builds=Mock(
            return_value=_native.STATUS_NOT_IMPLEMENTED
        ),
        generativeqc_batch_get_item_failure_detail_v1=Mock(
            return_value=_native.STATUS_NOT_IMPLEMENTED
        ),
        generativeqc_batch_get_scf_diagnostic=Mock(
            return_value=_native.STATUS_NOT_IMPLEMENTED
        ),
        generativeqc_calculation_prepare=handle,
        generativeqc_calculation_execute=Mock(side_effect=execute_calculation),
        generativeqc_calculation_destroy=Mock(return_value=0),
        generativeqc_calculation_get_scf_diagnostic=Mock(
            return_value=_native.STATUS_NOT_IMPLEMENTED
        ),
        generativeqc_status_message=Mock(return_value=b"dummy native status"),
    )
    state.library = library
    install_initial_guess_default_stub(library)
    monkeypatch.setattr(_native, "load_library", lambda **kwargs: library)

    install_registry_stub(
        library,
        lambda method: (
            FORCES if method in (_native.METHOD_RHF, _native.METHOD_UHF) else ENERGY
        ),
    )
    monkeypatch.setattr(
        Calculator, "_create_native_system", lambda *args, **kwargs: ctypes.c_void_p(1)
    )
    monkeypatch.setattr(Calculator, "_precision_report", lambda *args: None)
    monkeypatch.setattr(
        Calculator, "_incremental_direct_jk_diagnostic", lambda *args: None
    )
    for module in (batch_module,):
        monkeypatch.setattr(module, "read_ks_diagnostic", lambda *args, **kwargs: None)
        monkeypatch.setattr(
            module, "read_ks_transport_diagnostic", lambda *args, **kwargs: None
        )
    from generativeqc import ks_diagnostics

    monkeypatch.setattr(
        ks_diagnostics, "read_ks_diagnostic", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(
        ks_diagnostics, "read_ks_transport_diagnostic", lambda *args, **kwargs: None
    )

    def observe(
        library: object,
        plan: object,
        ledger: object,
        callback: object,
        **kwargs: object,
    ) -> tuple:
        state.observed.append(plan)
        return callback(), {"plan": plan.to_dict()}

    monkeypatch.setattr(resources_native, "observe_method_call", observe)

    return state


@pytest.mark.parametrize("method", ["rhf", "pbe-rks"])
@pytest.mark.parametrize(
    "schema,capabilities",
    [(None, None), (0, 7), (2, 7), (1, None), (1, 0), (1, 3), (1, 1 << 31)],
)
@pytest.mark.parametrize("selection", ["omitted", "auto"])
def test_missing_seed_policy_requires_explicit_choice(
    fake_native: typing.Any,
    method: str,
    schema: int | None,
    capabilities: int | None,
    selection: str,
) -> None:
    del fake_native.library.generativeqc_initial_guess_default_kind_v1
    if schema is not None:
        fake_native.library.generativeqc_initial_guess_options_version = Mock(
            return_value=schema
        )
    if capabilities is not None:
        fake_native.library.generativeqc_initial_guess_capabilities_v1 = Mock(
            return_value=capabilities
        )
    options = {} if selection == "omitted" else {"initial_guess": "auto"}
    with pytest.raises(NotImplementedError, match="initial_guess_default_kind_v1"):
        Calculator(method=method, **options)
    core = Calculator(method=method, initial_guess=None)
    assert core.initial_guess is None
    for systems in ([WATER], [[("Ca", (0.0, 0.0, 0.0))]]):
        assert not core._method_descriptor(systems=systems).initial_guess
    target = object()
    from generativeqc.initial_guess import with_initial_guess_resources

    assert with_initial_guess_resources(target, core, [WATER], None, None) is target
    for kind in ("minao", "hf", "lda"):
        if schema == 1:
            # A pre-query library may already support an explicit provider;
            # preserve its existing native parser/domain rejection contract.
            explicit = Calculator(method=method, initial_guess=InitialGuessSpec(kind))
            assert explicit.initial_guess == InitialGuessSpec(kind)
        else:
            with pytest.raises(NotImplementedError, match="preliminary SCF"):
                Calculator(method=method, initial_guess=InitialGuessSpec(kind))


@pytest.mark.parametrize("method", ["rhf", "pbe-rks"])
@pytest.mark.parametrize("capabilities", [4, 7, 4 | (1 << 31)])
@pytest.mark.parametrize("selection", ["omitted", "auto"])
def test_automatic_guess_uses_supported_native_schema(
    fake_native: typing.Any, method: str, capabilities: int, selection: str
) -> None:
    fake_native.library.generativeqc_initial_guess_options_version = Mock(
        return_value=1
    )
    fake_native.library.generativeqc_initial_guess_capabilities_v1 = Mock(
        return_value=capabilities
    )
    policy = PolicyQuery(_native.INITIAL_GUESS_AUTO_CPU)
    fake_native.library.generativeqc_initial_guess_default_kind_v1 = policy
    options = {} if selection == "omitted" else {"initial_guess": "auto"}
    automatic = Calculator(method=method, **options)
    assert automatic.initial_guess == InitialGuessSpec("minao")
    assert (
        automatic._method_descriptor(systems=[WATER]).initial_guess.contents.kind
        == _native.INITIAL_GUESS_AUTO_CPU
    )
    assert (
        automatic._method_descriptor(
            systems=[[("Ca", (0.0, 0.0, 0.0))]]
        ).initial_guess.contents.kind
        == _native.INITIAL_GUESS_AUTO_CPU
    )
    assert len(policy.requests) == 1
    assert Calculator(method=method, initial_guess=None).initial_guess is None
    explicit = Calculator(method=method, initial_guess=InitialGuessSpec("minao"))
    assert explicit._method_descriptor(systems=[WATER]).initial_guess.contents.kind == 3


@pytest.mark.parametrize("method", ["rhf", "pbe-rks"])
@pytest.mark.parametrize("selection", ["omitted", "auto"])
@pytest.mark.parametrize("fitted", [False, True])
@pytest.mark.parametrize("native_kind", [0, _native.INITIAL_GUESS_AUTO_HUCKEL_CPU])
def test_supported_huckel_bits_obey_native_policy(
    fake_native: typing.Any,
    method: str,
    selection: str,
    fitted: bool,
    native_kind: int,
) -> None:
    fake_native.library.generativeqc_initial_guess_options_version = Mock(
        return_value=1
    )
    capabilities = _native.INITIAL_GUESS_CAPABILITY_HUCKEL
    if fitted:
        capabilities |= _native.INITIAL_GUESS_CAPABILITY_HUCKEL_DF
    fake_native.library.generativeqc_initial_guess_capabilities_v1 = Mock(
        return_value=capabilities
    )

    fake_native.library.generativeqc_initial_guess_default_kind_v1 = PolicyQuery(
        native_kind
    )
    options = {} if selection == "omitted" else {"initial_guess": "auto"}
    automatic = Calculator(
        method=method, density_fitting="cpu" if fitted else "none", **options
    )
    expected = InitialGuessSpec("huckel") if native_kind else None
    assert automatic.initial_guess == expected
    descriptor = automatic._method_descriptor(systems=[WATER])
    if native_kind:
        assert descriptor.initial_guess.contents.kind == native_kind
    else:
        assert not descriptor.initial_guess


@pytest.mark.parametrize(
    "method,options",
    [
        ("uhf", {}),
        ("pbe-uks", {}),
        ("rhf", {"device": "cuda"}),
        ("pbe-rks", {"device": "cuda", "precision": "auto"}),
        ("rhf", {"density_fitting": "cpu"}),
    ],
)
def test_positive_capability_does_not_expand_automatic_domains(
    fake_native: typing.Any, method: str, options: dict
) -> None:
    fake_native.library.generativeqc_initial_guess_options_version = Mock(
        return_value=1
    )
    fake_native.library.generativeqc_initial_guess_capabilities_v1 = Mock(
        return_value=7
    )
    automatic = Calculator(method=method, **options)
    core = Calculator(method=method, initial_guess=None, **options)
    assert automatic.initial_guess is None
    assert automatic.capabilities == core.capabilities
    assert not automatic._method_descriptor(systems=[WATER]).initial_guess


@pytest.mark.parametrize("error", [RuntimeError, NotImplementedError])
def test_automatic_guess_does_not_hide_unexpected_native_query_failure(
    fake_native: typing.Any, error: type[Exception]
) -> None:
    fake_native.library.generativeqc_initial_guess_options_version = Mock(
        return_value=1
    )
    fake_native.library.generativeqc_initial_guess_default_kind_v1 = Mock(
        side_effect=error("native feature query failed")
    )
    with pytest.raises(error, match="native feature query failed"):
        Calculator(method="pbe-rks")
    assert Calculator(method="pbe-rks", initial_guess=None).initial_guess is None
    explicit = Calculator(method="pbe-rks", initial_guess=InitialGuessSpec("minao"))
    assert explicit.initial_guess == InitialGuessSpec("minao")


@pytest.mark.parametrize(
    "method",
    [
        "lda-rks",
        "pbe-rks",
        "lda-uks",
        "pbe-uks",
        "libxc:LDA_C_CHACHIYO",
        "libxc:GGA_X_APBE",
        "libxc:MGGA_X_LTA",
        "libxc-uks:LDA_C_CHACHIYO",
        "libxc-uks:GGA_X_APBE",
        "libxc-uks:MGGA_X_LTA",
    ],
)
@pytest.mark.parametrize("basis", ["sto-3g", "def2-svp"])
def test_energy_defaults_preserve_one_shot_and_batch_domains(
    fake_native: typing.Any,
    monkeypatch: typing.Any,
    method: typing.Any,
    basis: typing.Any,
) -> typing.Any:
    calculator = Calculator(
        method=method, basis=basis, resource_budget=ResourceBudget(host_bytes=128 << 20)
    )
    assert calculator.capabilities.supported_properties == FORCES
    force = Mock(side_effect=AssertionError("energy default entered force consumer"))
    monkeypatch.setattr(PreparedBatch, "_public_dft_cpu_force", force)
    for properties in (None, ENERGY):
        assert calculator.singlepoint(WATER, properties=properties).forces is None
        with calculator.prepare_batch([WATER]) as batch:
            assert (
                batch.execute(strict=True, properties=properties).items[0].forces
                is None
            )
            assert batch.resource_plan.requests[0].identity.observables == ("energy",)
    assert calculator.batch_singlepoint([WATER], strict=True).items[0].forces is None
    force.assert_not_called()


@pytest.mark.parametrize(
    "method", ["pbe-rks", "libxc:GGA_X_APBE", "libxc-uks:MGGA_X_LTA"]
)
def test_explicit_small_force_routes_and_budget_transitions(
    fake_native: typing.Any, method: str
) -> typing.Any:
    calc = Calculator(
        method=method, resource_budget=ResourceBudget(host_bytes=512 << 20)
    )
    np.testing.assert_array_equal(calc.singlepoint(H2, properties=FORCES).forces, 1.0)
    with calc.prepare_batch([H2]) as batch:
        for properties in (FORCES, ENERGY, FORCES):
            result = batch.execute(strict=True, properties=properties)
            if properties == FORCES:
                np.testing.assert_array_equal(result.items[0].forces, 1.0)
            else:
                assert result.items[0].forces is None
            assert (
                set(batch.resource_plan.requests[0].identity.observables) == properties
            )
            assert (
                set(fake_native.observed[-1].requests[0].identity.observables)
                == properties
            )
        assert batch.execute(strict=True).items[0].forces is None


@pytest.mark.parametrize(
    "field,value",
    [
        ("_automatic_libxc_name", "GGA_C_APBE"),
        ("_device_name", "cuda"),
        ("_density_fitting_mode", 1),
        ("_precision_mode", 99),
        ("_dispersion_method_ir", object()),
    ],
)
def test_automatic_force_context_rejects_wrong_point_or_provider(
    fake_native: typing.Any,
    field: str,
    value: typing.Any,
) -> None:
    calculator = Calculator(method="libxc:GGA_X_APBE", basis="sto-3g", device="cpu")
    assert qualified_direct_semilocal_context(calculator)
    setattr(calculator, field, value)
    assert not qualified_direct_semilocal_context(calculator)


def test_automatic_ecp_context_admits_qualified_forces(
    fake_native: typing.Any,
) -> None:
    """Automatic Libxc CPU forces reuse the orthogonal s/p/d ECP one-electron owner."""
    calculator = Calculator(method="libxc:GGA_X_APBE", basis=_synthetic_ecp_basis())
    assert not qualified_direct_semilocal_context(calculator)
    assert calculator.capabilities.supported_properties == FORCES


@pytest.mark.parametrize("declined", [0, 1])
def test_conservative_cpu_metadata_preserves_mixed_native_force_results(
    fake_native: typing.Any, monkeypatch: pytest.MonkeyPatch, declined: int
) -> None:
    """Model mixed native force admission independently of the basis catalog."""
    calculator = Calculator(method="pbe0-rks", device="cpu")
    monkeypatch.setattr(
        calculator,
        "_capabilities",
        replace(calculator.capabilities, supported_properties=ENERGY),
    )

    def prepared_properties(handle: object, index: int, output: object) -> int:
        output._obj.value = _native.PROPERTY_ENERGY
        if index != declined:
            output._obj.value |= _native.PROPERTY_FORCES
        return _native.STATUS_SUCCESS

    def execute(
        handle: object, inputs: object, count: int, outputs: object, size: int
    ) -> int:
        assert size == 2
        for index, output in enumerate(outputs):
            assert output.force_count == 6
            if index == declined:
                output.status = _native.STATUS_NOT_IMPLEMENTED
            else:
                output.status = _native.STATUS_SUCCESS
                output.converged = 1
                output.energy = -1.0
                for component in range(output.force_count):
                    output.forces[component] = component
        return _native.STATUS_SUCCESS

    def forbidden(*args: object) -> None:
        pytest.fail("mixed CPU force replay used the retired compatibility controller")

    library = fake_native.library
    monkeypatch.setattr(
        library, "generativeqc_ks_batch_supported_properties_v1", prepared_properties
    )
    monkeypatch.setattr(library, "generativeqc_batch_execute", execute)
    monkeypatch.setattr(PreparedBatch, "_public_dft_cpu_force", forbidden)
    with calculator.prepare_batch([H2, H2]) as batch:
        result = batch.execute(properties=FORCES)
        assert result.failure_indices == (declined,)
        assert result.items[declined].status == _native.STATUS_NOT_IMPLEMENTED
        assert result.items[declined].forces is None
        assert result.items[1 - declined].converged
        np.testing.assert_array_equal(
            result.items[1 - declined].forces, np.arange(6).reshape(2, 3)
        )
        with pytest.raises(RuntimeError, match=rf"batched item failures: {declined}:"):
            batch.execute(strict=True, properties=FORCES)


def test_force_upgrade_over_budget_preserves_plan_and_skips_replay(
    fake_native: typing.Any,
) -> typing.Any:
    calc = Calculator(
        method="pbe-rks", resource_budget=ResourceBudget(host_bytes=128 << 20)
    )
    with calc.prepare_batch([H2]) as batch:
        original = batch.resource_plan
        with pytest.raises(MemoryError, match="CPU forces"):
            batch.execute(strict=True, properties=FORCES)
        assert batch.resource_plan is original
        fake_native.library.generativeqc_batch_execute.assert_not_called()
        assert batch.execute(strict=True).items[0].forces is None
    with pytest.raises(MemoryError):
        calc.singlepoint(H2, properties=FORCES)


@pytest.mark.parametrize("fail_force", [False, True])
def test_failed_replay_does_not_commit_output_plan(
    fake_native: typing.Any, fail_force: bool
) -> typing.Any:
    calc = Calculator(
        method="pbe-rks", resource_budget=ResourceBudget(host_bytes=512 << 20)
    )
    with calc.prepare_batch([H2]) as batch:
        initial = batch.resource_plan
        fake_native.force_fail = fail_force
        fake_native.fail = not fail_force
        with pytest.raises(RuntimeError):
            batch.execute(strict=True, properties=FORCES)
        assert batch.resource_plan is initial
        assert (
            set(
                batch.resource_diagnostics["plan"]["requests"][0]["identity"][
                    "observables"
                ]
            )
            == FORCES
        )
        fake_native.fail = fake_native.force_fail = False
        batch.execute(strict=True, properties=FORCES)
        force_plan = batch.resource_plan
        fake_native.force_fail = True
        failed_force = batch.execute(properties=FORCES).items[0]
        assert failed_force.status == _native.STATUS_OUT_OF_MEMORY
        assert failed_force.forces is None
        assert batch.resource_plan is force_plan
        fake_native.force_fail = False
        fake_native.fail = True
        result = batch.execute(properties=ENERGY)
        assert not result.items[0].succeeded
        assert batch.resource_plan is force_plan
        assert (
            set(
                batch.resource_diagnostics["plan"]["requests"][0]["identity"][
                    "observables"
                ]
            )
            == ENERGY
        )
        fake_native.fail = False
        batch.execute(strict=True, properties=ENERGY)
        assert batch.resource_plan.requests[0].identity.observables == ("energy",)


def test_estimates_track_requested_outputs(fake_native: typing.Any) -> typing.Any:
    calc = Calculator(method="pbe-rks", basis="def2-svp")
    for properties in (None, ENERGY):
        plan = calc.estimate_resources(
            [WATER], properties=properties, budget=ResourceBudget(host_bytes=128 << 20)
        ).require_feasible()
        assert plan.requests[0].identity.observables == ("energy",)
    small = Calculator(method="pbe-rks")
    force = small.estimate_resources([H2], properties=FORCES)
    assert force.requests[0].identity.observables == ("energy", "forces")
    assert force.peak_bytes["host"] >= 256 << 20
    assert (
        small.estimate_resources(
            [H2], properties=FORCES, budget=ResourceBudget(host_bytes=128 << 20)
        ).status
        == "infeasible"
    )


@pytest.mark.parametrize("method", ["pbe-rks", "pbe-uks"])
def test_nonlocal_contexts_do_not_advertise_rejected_forces(
    fake_native: typing.Any, method: typing.Any
) -> typing.Any:
    spin = "polarized" if method.endswith("uks") else "unpolarized"
    graph = resolve_method(
        MethodSpec(
            "PBE+vv10",
            (("GGA_X_PBE", Fraction(1)), ("GGA_C_PBE", Fraction(1))),
            nonlocal_correlation=original_nonlocal_correlation("vv10"),
        ),
        spin=spin,
    )
    calc = Calculator(
        method=graph,
        ks_options=KsOptions(
            grid=GridSpec(radial_points=3, angular_polar=2, angular_azimuth=4)
        ),
    )
    assert calc.capabilities.supported_properties == ENERGY
    assert calc._default_properties() == ENERGY
    with pytest.raises(ValueError, match="does not support properties: forces"):
        calc.singlepoint(H2, properties=FORCES)


def _synthetic_ecp_basis() -> BasisSet:
    return BasisSet(
        "synthetic",
        (
            ElementBasis(1, (BasisShell(0, ("1",), (("1",),)),)),
            ElementBasis(
                11,
                (BasisShell(0, ("1",), (("1",),)),),
                ecp_core_electrons=10,
                ecp_data=json.dumps(
                    [
                        {
                            "ecp_type": "scalar_ecp",
                            "angular_momentum": [0],
                            "r_exponents": [2],
                            "gaussian_exponents": ["0.8"],
                            "coefficients": [["-2"]],
                        }
                    ]
                ),
            ),
        ),
        BasisProvenance("synthetic", "1", "CC0", "0" * 64),
    )


def test_existing_ecp_and_hf_defaults_stay_force_enabled(
    fake_native: typing.Any,
) -> typing.Any:
    ecp = _synthetic_ecp_basis()
    for method, basis in (("pbe-rks", ecp), ("rhf", "sto-3g"), ("uhf", "sto-3g")):
        calc = Calculator(method=method, basis=basis)
        assert calc._default_properties() == FORCES
        assert calc._default_properties(batch=True) == FORCES


def test_diagnostic_force_numeric_caps_stay_closed(
    fake_native: typing.Any, monkeypatch: typing.Any
) -> typing.Any:
    calc = Calculator(method="pbe-rks", basis="def2-svp")
    from generativeqc_compiler import dft

    basis = SimpleNamespace(
        nao=800,
        natom=3,
        nprimitive=800,
        shells=(SimpleNamespace(angular_momentum=2),),
    )

    class AO:
        def __enter__(self) -> typing.Any:
            return basis

        def __exit__(self, *args: object) -> typing.Any:
            return None

    monkeypatch.setattr(dft, "NativeAO", lambda *args, **kwargs: AO())
    with (
        calc.prepare_batch([WATER]) as batch,
        pytest.raises(ValueError, match="additional-host byte budget exceeded"),
    ):
        batch._public_dft_cpu_force(0, batch._systems[0])
    for shape in ((17, 3, 22), (2, 9, 6), (2, 2, 129)):
        inventory = cpu_force_inventory(
            SimpleNamespace(
                nao=shape[0],
                natom=shape[1],
                nprimitive=shape[2],
                shells=basis.shells,
            ),
            grid_points=10,
            ecp_terms=0,
        )
        assert 0 < sum(inventory.values()) < CPU_FORCE_HOST_CAP


@pytest.mark.parametrize("method", ("pbe-rks", "wb97m-v-rks"))
@pytest.mark.parametrize(
    ("headroom", "has_quote", "expected"),
    (
        (-1, True, "base-refusal"),
        (0, False, "admitted"),
        (687, True, "direct-refusal"),
        (688, True, "admitted"),
    ),
    ids=("before-snapshot", "no-quote", "one-byte-short", "exact"),
)
def test_diagnostic_cpu_force_admits_the_direct_reservation_before_execution(
    fake_native: typing.Any,
    monkeypatch: pytest.MonkeyPatch,
    method: str,
    headroom: int,
    has_quote: bool,
    expected: str,
) -> None:
    from generativeqc import _cpu_force_resources, _stationary_cpu
    from generativeqc._dft_gradient import StationaryKsState
    from generativeqc_compiler import dft

    grid = GridSpec(8, 4, 8)
    calc = Calculator(method=method, ks_options=KsOptions(grid=grid))
    plan = calc.ks_options.execution_plan
    basis = SimpleNamespace(
        natom=2, nao=2, nprimitive=6, shells=(SimpleNamespace(angular_momentum=0),)
    )

    class AO:
        def __enter__(self) -> typing.Any:
            return basis

        def __exit__(self, *args: object) -> None:
            return None

    base_bytes = sum(
        cpu_force_inventory(
            basis,
            grid_points=grid.point_count((1, 1)),
            ecp_terms=0,
            nonlocal_correlation=plan.nonlocal_correlation is not None,
            range_exchange_sources=sum(
                term.operator in ("short-range", "long-range") for term in plan.exchange
            ),
            library=fake_native.library,
        ).values()
    )
    source = SimpleNamespace(
        backend="cpu",
        hamiltonian="all-electron",
        method_ir=calc.ks_options.method_ir,
        cpu_direct_integral_source_capacity=Mock(
            return_value=256 if has_quote else None
        ),
        close=Mock(),
    )
    # Two atoms use 432 publication bytes in addition to the 256-byte quote.
    cap = base_bytes + headroom
    snapshot = Mock(return_value=SimpleNamespace(_source=source))
    derivative = Mock(return_value=SimpleNamespace(gradient=np.zeros((2, 3)), work={}))
    monkeypatch.setattr(dft, "NativeAO", lambda *args, **kwargs: AO())
    monkeypatch.setattr(StationaryKsState, "from_native", snapshot)
    monkeypatch.setattr(_stationary_cpu, "complete_rks_gradient_diagnostic", derivative)
    monkeypatch.setattr(_cpu_force_resources, "CPU_FORCE_HOST_CAP", cap)

    with calc.prepare_batch([H2]) as batch:
        if expected == "admitted":
            forces, _ = batch._public_dft_cpu_force(0, batch._systems[0])
            np.testing.assert_array_equal(forces, np.zeros((2, 3)))
            derivative.assert_called()
        else:
            with pytest.raises(
                ValueError, match="additional-host byte budget exceeded"
            ):
                batch._public_dft_cpu_force(0, batch._systems[0])
            derivative.assert_not_called()

    if expected == "base-refusal":
        snapshot.assert_not_called()
        source.cpu_direct_integral_source_capacity.assert_not_called()
        source.close.assert_not_called()
    else:
        snapshot.assert_called()
        source.close.assert_called_once()


@pytest.mark.parametrize("failure", [MemoryError, ValueError])
def test_constructor_failure_still_releases_handles(
    fake_native: typing.Any, failure: type[Exception]
) -> None:
    original = fake_native.library.generativeqc_batch_prepare

    def fail(*args: typing.Any) -> int:
        original(*args)
        raise failure("injected preparation failure")

    fake_native.library.generativeqc_batch_prepare = fail
    calculator = Calculator(method="pbe-rks", resource_budget=ResourceBudget())
    with pytest.raises(failure, match="injected preparation failure"):
        calculator.prepare_batch([H2])
    fake_native.library.generativeqc_batch_destroy.assert_called_once()
    fake_native.library.generativeqc_context_destroy.assert_called_once()


def test_supplied_force_plan_and_other_owners_survive_output_changes(
    fake_native: typing.Any,
) -> None:
    from generativeqc_compiler.common.resources import plan_resources

    calculator = Calculator(method="pbe-rks")
    force_plan = calculator.estimate_resources([H2], properties=FORCES)
    unrelated = replace(force_plan.requests[0], name="unrelated")
    supplied = plan_resources(
        (*force_plan.requests, unrelated), ResourceBudget(host_bytes=1 << 30)
    )
    with calculator.prepare_batch([H2], resource_plan=supplied) as batch:
        assert batch.resource_plan is supplied
        batch.execute(strict=True, properties=ENERGY)
        assert batch.resource_plan.selections == supplied.selections
        assert batch.resource_plan.requests[1] == unrelated
        assert batch.resource_plan.requests[0].identity.observables == ("energy",)
        batch.execute(strict=True, properties=FORCES)
        assert batch.resource_plan == supplied


def test_existing_hybrid_and_fitted_defaults_remain_conservative(
    fake_native: typing.Any,
) -> None:
    hybrid = Calculator(method="pbe0-rks", ks_options=KsOptions(grid=GridSpec()))
    assert hybrid._default_properties() == FORCES
    assert hybrid._default_properties(batch=True) == FORCES
    for properties in (None, ENERGY, FORCES):
        assert hybrid.estimate_resources([H2], properties=properties).requests[
            0
        ].identity.observables == ("energy", "forces")
    fitted = Calculator(
        method="pbe-rks", density_fitting="cpu", auxiliary_basis="sto-3g"
    )
    assert fitted._default_properties() == FORCES
    assert fitted._default_properties(batch=True) == FORCES


@pytest.mark.parametrize("method,ao_order", [("lda-rks", 0), ("pbe-rks", 1)])
def test_preparation_and_force_replay_admit_only_requested_derivatives(
    fake_native: typing.Any,
    monkeypatch: pytest.MonkeyPatch,
    method: str,
    ao_order: int,
) -> None:
    calculator = Calculator(method=method)
    calls = []
    basis_capability = calculator_module.basis_capability

    def record(*args: typing.Any, **kwargs: typing.Any) -> typing.Any:
        calls.append((kwargs["operator"], kwargs["derivative_order"]))
        return basis_capability(*args, **kwargs)

    monkeypatch.setattr(calculator_module, "basis_capability", record)
    with calculator.prepare_batch([H2]) as batch:
        assert ("ao", ao_order) in calls
        assert all(order == 0 for operator, order in calls if operator != "ao")
        calls.clear()
        batch.execute(strict=True, properties=FORCES)
        assert all(
            (operator, 1) in calls
            for operator in ("overlap", "kinetic", "nuclear_attraction", "eri")
        )
    calls.clear()
    plan = calculator.estimate_resources([H2], properties=FORCES)
    with calculator.prepare_batch([H2], resource_plan=plan):
        assert ("eri", 1) in calls


def test_force_derivative_rejection_precedes_native_replay(
    fake_native: typing.Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calculator = Calculator(method="pbe-rks")
    basis_capability = calculator_module.basis_capability

    def reject_derivative(*args: typing.Any, **kwargs: typing.Any) -> typing.Any:
        report = basis_capability(*args, **kwargs)
        if kwargs["operator"] != "ao" and kwargs["derivative_order"]:
            report = {
                **report,
                "eligible": False,
                "reasons": ["injected unavailable force derivative"],
            }
        return report

    monkeypatch.setattr(calculator_module, "basis_capability", reject_derivative)
    with calculator.prepare_batch([H2]) as batch:
        with pytest.raises(NotImplementedError, match="unavailable force derivative"):
            batch.execute(strict=True, properties=FORCES)
        fake_native.library.generativeqc_batch_execute.assert_not_called()
        assert batch.execute(strict=True, properties=ENERGY).items[0].forces is None


@pytest.mark.parametrize("method", ["PBE-D3(BJ)", "PBE0-D3(BJ)"])
@pytest.mark.parametrize("spin", ["unpolarized", "polarized"])
def test_d3_composition_reuses_electronic_force_and_adds_gradient_once(
    fake_native: typing.Any, monkeypatch: pytest.MonkeyPatch, method: str, spin: str
) -> None:
    from generativeqc import dispersion as dispersion_module
    from generativeqc.dispersion import D3CorrectionResult

    requested = []
    native_force_counts: list[int] = []
    electronic_force = np.array([[1.0, -2.0, 3.0], [-1.0, 2.0, -3.0]])
    d3_gradient = 0.25
    native_execute = fake_native.library.generativeqc_batch_execute
    execute_electronic = native_execute.side_effect

    def publish_electronic_forces(
        handle: object,
        inputs: object,
        input_count: int,
        outputs: ctypes.Array[_native.BatchItemResultDescriptor],
        output_count: int,
    ) -> int:
        """Publish electronic forces through the caller-owned native result buffer."""
        status = execute_electronic(handle, inputs, input_count, outputs, output_count)
        for output in outputs:
            native_force_counts.append(output.force_count)
            if output.force_count:
                assert output.force_count == electronic_force.size
                destination = np.ctypeslib.as_array(
                    output.forces, shape=(output.force_count,)
                )
                destination[:] = electronic_force.ravel()
        return status

    class Correction:
        def __init__(
            self, graph: object, systems: typing.Any, **kwargs: object
        ) -> None:
            self.counts = tuple(len(numbers) for numbers, _ in systems)

        def execute(self, geometries: object, *, gradients: bool) -> tuple:
            requested.append(gradients)
            return tuple(
                D3CorrectionResult(
                    0,
                    -0.125,
                    np.full((count, 3), d3_gradient) if gradients else None,
                    "cpu",
                    "success",
                    "stub",
                    "stub",
                    "stub",
                    "stub",
                )
                for count in self.counts
            )

        def diagnostic(self) -> None:
            return None

        def close(self) -> None:
            pass

    monkeypatch.setattr(dispersion_module, "D3CorrectionBatch", Correction)
    monkeypatch.setattr(native_execute, "side_effect", publish_electronic_forces)
    calculator = Calculator(
        method=resolve_method(method, spin=spin), ks_options=KsOptions(grid=GridSpec())
    )
    assert calculator.capabilities.supported_properties == FORCES
    with calculator.prepare_batch([H2]) as batch:
        for properties in (ENERGY, FORCES, ENERGY):
            item = batch.execute(strict=True, properties=properties).items[0]
            assert item.energy == -1.125
            if properties == FORCES:
                np.testing.assert_array_equal(
                    item.forces, electronic_force - d3_gradient
                )
            else:
                assert item.forces is None
    assert requested == [False, True, False]
    assert native_force_counts == [0, electronic_force.size, 0]


@pytest.mark.parametrize("spin", ["unpolarized", "polarized"])
def test_ecp_dispersion_force_gate_admits_both_d3_and_d4(
    fake_native: typing.Any, spin: str
) -> None:
    basis = _synthetic_ecp_basis()
    d3 = Calculator(
        method=resolve_method("PBE-D3(BJ)", spin=spin),
        basis=basis,
        ks_options=KsOptions(grid=GridSpec()),
    )
    assert d3.capabilities.supported_properties == FORCES
    d4 = Calculator(
        method=resolve_method("PBE-D4(BJ-EEQ-ATM)", spin=spin),
        basis=basis,
        ks_options=KsOptions(grid=GridSpec()),
    )
    assert d4.capabilities.supported_properties == FORCES
    if spin == "unpolarized":
        intrinsic = Calculator(
            method="pbe-d4-rks", basis=basis, ks_options=KsOptions(grid=GridSpec())
        )
        assert intrinsic.capabilities.supported_properties == FORCES


@pytest.mark.parametrize("mode", ["named", "explicit", "resolved"])
def test_intrinsic_d4_constructor_does_not_request_second_order_projection(
    fake_native: typing.Any, mode: str
) -> None:
    graph = resolve_method("PBE-D4(BJ-EEQ-ATM)", spin="unpolarized")
    options = KsOptions(grid=GridSpec())
    if mode == "explicit":
        options = KsOptions(composition=graph, grid=GridSpec())
    elif mode == "resolved":
        options = Calculator(method="pbe-d4-rks", ks_options=options).ks_options
    calculator = Calculator(method="pbe-d4-rks", ks_options=options)
    assert calculator.ks_options.method_ir.identity == graph.identity
    assert calculator.capabilities.supported_properties == FORCES
    assert calculator.second_order_capabilities == {"hessian", "hvp"}
