"""ECP metadata-only native authority, compatibility and capacity boundaries."""

import ctypes
import json
import typing
from dataclasses import replace
from types import SimpleNamespace

import pytest
from generativeqc import (
    BasisProvenance,
    BasisSet,
    BasisShell,
    Calculator,
    ElementBasis,
    ResourceBudget,
    _native,
    resources_hf,
    resources_ks,
)
from generativeqc.resources_hf import estimate_hf_resources
from generativeqc.resources_ks import estimate_ks_resources


@pytest.fixture(scope="module")
def library() -> typing.Any:
    """Require the installed scalar query, including in CPU-only builds."""
    loaded = _native.load_library(device="cpu")
    assert hasattr(loaded, "generativeqc_resource_ecp_workspace_v1")
    return loaded


def item(
    nao: int = 16,
    cartesian_nao: int = 19,
    atoms: int = 2,
    primitives: int = 10,
    terms: int = 5,
) -> dict[str, typing.Any]:
    """Public and Cartesian counts deliberately differ at the CUDA tile gate."""
    return {
        "atoms": atoms,
        "orbital": {
            "nbf": nao,
            "cartesian_nbf": cartesian_nao,
            "primitives": primitives,
            "ecp_terms": terms,
        },
    }


@pytest.mark.parametrize("cuda", (False, True))
@pytest.mark.parametrize(
    "shape",
    (
        (1, 1, 1, 1, 1),
        (16, 19, 2, 10, 5),
        (17, 20, 2, 10, 5),
        (9, 15, 3, 20, 7),
        (50, 56, 4, 80, 12),
    ),
)
def test_native_matches_independent_portable_ecp_bound(
    library: typing.Any, shape: tuple[int, ...], cuda: bool
) -> None:
    """CUDA here selects scalar scheduling arithmetic, never a CUDA context."""
    topology = item(*shape)
    expected = resources_hf._ecp_workspace(topology, cuda=cuda)
    assert resources_hf._ecp_workspace(topology, cuda=cuda, library=library) == expected


@pytest.mark.parametrize("cartesian_nao,atoms", ((1, 1), (1024, 40)))
@pytest.mark.parametrize("native", (False, True))
def test_cpu_inventory_covers_analytic_scratch_and_compensated_publication(
    library: typing.Any, cartesian_nao: int, atoms: int, native: bool
) -> None:
    """Exercise both fixed-scratch and derivative-output dominated shapes."""
    from generativeqc_compiler.integral.ecp_policy import (
        GAUSSIAN_MAX_SCRATCH_DOUBLES,
    )

    topology = item(
        nao=cartesian_nao,
        cartesian_nao=cartesian_nao,
        atoms=atoms,
        primitives=cartesian_nao,
    )
    minimum = 48 * cartesian_nao**2 * (1 + 3 * atoms) + 8 * GAUSSIAN_MAX_SCRATCH_DOUBLES
    capacity = resources_hf._ecp_workspace(
        topology, library=library if native else None
    )
    assert capacity >= minimum


@pytest.mark.parametrize("cuda", (False, True))
def test_native_authority_does_not_retry_portable_or_load_a_provider(
    library: typing.Any, monkeypatch: pytest.MonkeyPatch, cuda: bool
) -> None:
    expected = resources_hf._ecp_workspace(item(), cuda=cuda)

    def forbidden(*args: typing.Any, **kwargs: typing.Any) -> typing.NoReturn:
        pytest.fail("native ECP sizing retried Python policy or loaded a provider")

    monkeypatch.setattr(resources_hf, "_portable_ecp_workspace", forbidden)
    monkeypatch.setattr(_native, "load_library", forbidden)
    assert resources_hf._ecp_workspace(item(), cuda=cuda, library=library) == expected


def test_library_free_sizing_never_loads_native_code(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected = resources_hf._ecp_workspace(item(), cuda=True)

    def forbidden(*args: typing.Any, **kwargs: typing.Any) -> typing.NoReturn:
        pytest.fail("portable metadata sizing implicitly loaded native code")

    monkeypatch.setattr(_native, "load_library", forbidden)
    assert resources_hf._ecp_workspace(item(), cuda=True) == expected


def test_selected_cuda_library_without_ecp_inventory_is_unsupported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A selected CUDA runtime cannot substitute Python ECP capacity arithmetic."""

    def forbidden(*args: typing.Any, **kwargs: typing.Any) -> typing.NoReturn:
        pytest.fail("selected CUDA ECP inventory retried portable capacity arithmetic")

    monkeypatch.setattr(resources_hf, "_portable_ecp_workspace", forbidden)
    with pytest.raises(NotImplementedError, match="selected CUDA library lacks"):
        resources_hf._ecp_workspace(item(), cuda=True, library=SimpleNamespace())


def test_all_electron_topology_needs_no_ecp_query_or_policy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbidden(*args: typing.Any, **kwargs: typing.Any) -> typing.NoReturn:
        pytest.fail("all-electron topology invoked ECP sizing")

    monkeypatch.setattr(resources_hf, "_portable_ecp_workspace", forbidden)
    loaded = SimpleNamespace(generativeqc_resource_ecp_workspace_v1=forbidden)
    assert resources_hf._ecp_workspace(item(terms=0), library=loaded) == 0
    assert resources_hf._ecp_workspace({"orbital": {}}, library=loaded) == 0


def test_discovered_rejection_does_not_retry_portable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def reject(*args: typing.Any) -> int:
        return 1

    def forbidden(*args: typing.Any, **kwargs: typing.Any) -> typing.NoReturn:
        pytest.fail("rejected ECP query silently retried portable sizing")

    monkeypatch.setattr(resources_hf, "_portable_ecp_workspace", forbidden)
    loaded = SimpleNamespace(generativeqc_resource_ecp_workspace_v1=reject)
    with pytest.raises(ValueError, match="native ECP workspace inventory rejected"):
        resources_hf._ecp_workspace(item(), library=loaded)


@pytest.mark.parametrize("value", (-1, 1 << 63, True, 1.5))
def test_invalid_shape_is_rejected_before_ctypes_conversion(
    value: typing.Any,
) -> None:
    def forbidden(*args: typing.Any, **kwargs: typing.Any) -> typing.NoReturn:
        pytest.fail("invalid ECP dimension reached the native ABI")

    loaded = SimpleNamespace(generativeqc_resource_ecp_workspace_v1=forbidden)
    with pytest.raises((ValueError, TypeError)):
        resources_hf._ecp_workspace(item(primitives=value), library=loaded)


def test_invalid_native_output_cannot_wrap_into_a_budget() -> None:
    def oversized(*args: typing.Any) -> int:
        ctypes.cast(args[-1], ctypes.POINTER(ctypes.c_uint64))[0] = 1 << 63
        return 0

    loaded = SimpleNamespace(generativeqc_resource_ecp_workspace_v1=oversized)
    with pytest.raises(ValueError, match="ECP workspace"):
        resources_hf._ecp_workspace(item(), library=loaded)


@pytest.mark.parametrize(
    "shape,cuda",
    (
        ((0, 1, 1, 1, 1), 0),
        ((1, 0, 1, 1, 1), 0),
        ((1, 1, 0, 1, 1), 0),
        ((1, 1, 1, 1, 1), -1),
        ((1, 1, 1, 1, 1), 2),
        ((1, 1 << 62, 1, 1, 1), 0),
        ((1, 1, 1 << 62, 1, 1), 0),
        ((1, 1, 1, 1 << 62, 1), 0),
        ((1, 1, 1, 1, 1 << 62), 1),
    ),
)
def test_native_abi_rejection_preserves_output(
    library: typing.Any, shape: tuple[int, ...], cuda: int
) -> None:
    query = library.generativeqc_resource_ecp_workspace_v1
    query.argtypes = [ctypes.c_size_t] * 5 + [
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint64),
    ]
    query.restype = ctypes.c_int
    output = ctypes.c_uint64(12345)
    assert query(*shape, cuda, ctypes.byref(output)) != 0
    assert output.value == 12345
    assert query(*shape, cuda, None) != 0


@pytest.mark.parametrize("cuda", (False, True))
def test_largest_admissible_term_count_and_next_capacity_overflow(
    library: typing.Any, cuda: bool
) -> None:
    topology = item(nao=1, cartesian_nao=1, atoms=1, primitives=1, terms=1)
    base = resources_hf._ecp_workspace(topology, cuda=cuda) - 256
    terms = ((1 << 63) - 1 - base) // 256
    topology["orbital"]["ecp_terms"] = terms
    expected = resources_hf._ecp_workspace(topology, cuda=cuda)
    assert expected <= (1 << 63) - 1 < expected + 256
    assert resources_hf._ecp_workspace(topology, cuda=cuda, library=library) == expected
    topology["orbital"]["ecp_terms"] += 1
    with pytest.raises(ValueError, match="native ECP workspace inventory rejected"):
        resources_hf._ecp_workspace(topology, cuda=cuda, library=library)


@pytest.fixture
def cuda_layout_library(library: typing.Any) -> typing.Any:
    """Stub CUDA layouts while retaining the real CPU-build ECP scalar ABI."""

    def layout(*args: typing.Any) -> int:
        output, count = args[-2:]
        for index in range(count):
            output[index] = 0
        return 0

    def scalar_layout(*args: typing.Any) -> int:
        return 0

    def version() -> int:
        return 1

    return SimpleNamespace(
        generativeqc_ks_catalog_plan_v1=library.generativeqc_ks_catalog_plan_v1,
        generativeqc_resource_compose_v1=library.generativeqc_resource_compose_v1,
        generativeqc_resource_hf_cuda_fleet_v1=library.generativeqc_resource_hf_cuda_fleet_v1,
        generativeqc_resource_ecp_workspace_v1=library.generativeqc_resource_ecp_workspace_v1,
        generativeqc_resource_ks_cuda_force_limits_v1=(
            library.generativeqc_resource_ks_cuda_force_limits_v1
        ),
        generativeqc_resource_small_hf_cuda_v2=layout,
        generativeqc_resource_ks_cuda_v2=layout,
        generativeqc_resource_quadrature_cuda_v1=scalar_layout,
        generativeqc_resource_ks_matrix_provider_cuda_v1=scalar_layout,
        generativeqc_ks_options_version=version,
        generativeqc_ks_resource_inventory_version_v1=version,
    )


def test_cuda_frontend_inventories_use_native_ecp_without_gpu_work(
    cuda_layout_library: typing.Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from generativeqc import resources_ks

    topology = item(nao=1, cartesian_nao=1, atoms=1, primitives=1, terms=1)
    topology.update(spins=1, grid_points=1)
    topology["orbital"].update(
        shells=1, shell_angular=(0,), shell_primitive_counts=(1,)
    )
    expected = resources_hf._ecp_workspace(topology, cuda=True)

    def forbidden(*args: typing.Any, **kwargs: typing.Any) -> typing.NoReturn:
        pytest.fail("CUDA resource adapter retried portable ECP policy")

    monkeypatch.setattr(resources_hf, "_portable_ecp_workspace", forbidden)
    hf = resources_hf._small_cuda_item_inventory(
        cuda_layout_library, topology, 8, "fp64", 1e-10, 1e-12
    )
    assert hf["ecp_workspace"] == expected
    rows, _, _, host = resources_hf._native_cuda_fleet_inventory(
        cuda_layout_library, (topology,), (hf,)
    )
    assert rows[0]["ecp_workspace"] == expected and host >= expected
    ks = resources_ks._cuda_item_inventory(
        cuda_layout_library,
        topology,
        diis_history=8,
        requires_first_ao_derivatives=False,
        functional_code=0,
        requires_tau=False,
        tile=1,
    )
    assert ks["setup"] == expected


@pytest.fixture(scope="module")
def basis() -> BasisSet:
    """Synthetic Na/H metadata; no external chemistry package or oracle lookup."""
    shell = BasisShell(0, ("1",), (("1",),))
    potential = {
        "ecp_type": "scalar_ecp",
        "angular_momentum": [0],
        "r_exponents": [2],
        "gaussian_exponents": ["1"],
        "coefficients": [["-1"]],
    }
    return BasisSet(
        "Synthetic ECP resource fixture",
        (
            ElementBasis(
                11,
                (shell,),
                ecp_core_electrons=10,
                ecp_data=json.dumps([potential]),
            ),
            ElementBasis(1, (shell,)),
        ),
        BasisProvenance("Synthetic test data", "1", "test-only", "0" * 64),
    )


def test_cuda_ks_host_quote_requires_selected_ecp_workspace_inventory(
    library: typing.Any, basis: BasisSet, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A CUDA host fleet composer cannot substitute for active ECP sizing."""
    selected = SimpleNamespace(
        generativeqc_resource_ks_cuda_host_fleet_v1=(
            library.generativeqc_resource_ks_cuda_host_fleet_v1
        ),
        generativeqc_resource_ks_cuda_fleet_v1=(
            library.generativeqc_resource_ks_cuda_fleet_v1
        ),
        generativeqc_resource_ks_cuda_force_limits_v1=(
            library.generativeqc_resource_ks_cuda_force_limits_v1
        ),
    )

    def forbidden(*args: typing.Any, **kwargs: typing.Any) -> typing.NoReturn:
        pytest.fail(
            "missing CUDA KS host ECP inventory reached fallback or device sizing"
        )

    monkeypatch.setattr(resources_hf, "_portable_ecp_workspace", forbidden)
    monkeypatch.setattr(resources_ks, "_cuda_leaf_inventory", forbidden)
    plan = estimate_ks_resources(
        [
            [("H", (0, 0, -0.7)), ("H", (0, 0, 0.7))],
            [("Na", (0, 0, 0)), ("H", (0, 0, 3))],
        ],
        basis=basis,
        method="pbe-rks",
        backend="cuda",
        library=selected,
    )
    assert plan.status == "unsupported"
    request = plan.requests[0]
    assert not request.candidates
    assert request.unsupported_reason == (
        "selected CUDA library lacks the ECP workspace inventory "
        "generativeqc_resource_ecp_workspace_v1 required for the KS host quote"
    )


@pytest.mark.parametrize("missing_ecp", (False, True))
def test_incomplete_cpu_ks_runtime_is_refused_before_preparation(
    library: typing.Any,
    basis: BasisSet,
    monkeypatch: pytest.MonkeyPatch,
    missing_ecp: bool,
) -> None:
    """Neither the leaf ABI nor offline dimensions authorize live preparation."""
    missing = (
        "generativeqc_resource_ecp_workspace_v1"
        if missing_ecp
        else "generativeqc_resource_ks_cpu_fleet_v1"
    )

    def forbidden(*args: typing.Any, **kwargs: typing.Any) -> typing.NoReturn:
        pytest.fail("incomplete KS runtime was used for sizing or preparation")

    class IncompleteRuntime:
        def __getattr__(self, name: str) -> typing.Any:
            if name == missing or (
                not missing_ecp and name == "generativeqc_resource_ks_cpu_fleet_v2"
            ):
                raise AttributeError(name)
            if name.startswith(
                (
                    "generativeqc_system_create",
                    "generativeqc_batch_prepare",
                    "generativeqc_calculation_prepare",
                    "generativeqc_context_create",
                )
            ):
                return forbidden
            return getattr(library, name)

    atoms = (
        [("Na", (0, 0, 0)), ("H", (0, 0, 3))]
        if missing_ecp
        else [("H", (0, 0, -0.7)), ("H", (0, 0, 0.7))]
    )
    calculator = Calculator(
        basis=basis if missing_ecp else "sto-3g",
        method="pbe-rks",
        resource_budget=ResourceBudget(host_bytes=2**30),
    )
    monkeypatch.setattr(calculator, "_library", IncompleteRuntime())
    monkeypatch.setattr(resources_ks, "_item_host_inventory", forbidden)
    with pytest.raises(NotImplementedError, match=f"CPU KS .*inventory {missing}"):
        calculator.prepare_batch([atoms])


@pytest.mark.parametrize("method", ("pbe-rks", "b3lyp-rks"))
@pytest.mark.parametrize("active_f_shell", (False, True))
@pytest.mark.parametrize("fragment", (False, True))
def test_cpu_ecp_force_capacity_uses_active_shells_and_retains_fragments(
    basis: BasisSet,
    monkeypatch: pytest.MonkeyPatch,
    method: str,
    active_f_shell: bool,
    fragment: bool,
) -> None:
    """Unused catalog f shells cannot erase an s/p/d endpoint's force budget."""
    f_shell = BasisShell(3, ("0.7",), (("1",),))
    elements = tuple(
        replace(element, shells=(*element.shells, f_shell))
        if active_f_shell and element.atomic_number == (1 if fragment else 11)
        else element
        for element in basis.elements
    )
    # A canonical multi-element catalog can retain higher-angular records for
    # elements absent from this system, including an all-electron ECP fragment.
    catalog = replace(basis, elements=(*elements, ElementBasis(2, (f_shell,))))
    systems = [
        [("H", (0, 0, -0.7)), ("H", (0, 0, 0.7))]
        if fragment
        else [("Na", (0, 0, 0)), ("H", (0, 0, 3))]
    ]

    def forbidden(*args: typing.Any, **kwargs: typing.Any) -> typing.NoReturn:
        pytest.fail("capacity planning attempted native capability discovery")

    monkeypatch.setattr(_native, "load_library", forbidden)
    options = {"basis": catalog, "method": method}
    default = estimate_ks_resources(systems, **options).require_feasible()
    force = estimate_ks_resources(
        systems, include_forces=True, **options
    ).require_feasible()
    if active_f_shell:
        # Newly admitted native f-shell forces still require an explicit plan
        # upgrade; capacity metadata never widens the compatibility consumer.
        assert default.requests[0].identity.observables == ("energy",)
        assert force.peak_bytes["host"] > default.peak_bytes["host"]
    else:
        assert default.requests == force.requests
        assert default.peak_bytes == force.peak_bytes
        assert default.requests[0].identity.observables == ("energy", "forces")
        without_unused = estimate_ks_resources(
            systems, basis=basis, method=method
        ).require_feasible()
        assert default.peak_bytes == without_unused.peak_bytes
    exact = ResourceBudget(host_bytes=force.peak_bytes["host"])
    estimate_ks_resources(
        systems, include_forces=True, budget=exact, **options
    ).require_feasible()
    below = ResourceBudget(host_bytes=force.peak_bytes["host"] - 1)
    rejected = estimate_ks_resources(
        systems, include_forces=True, budget=below, **options
    )
    with pytest.raises(MemoryError):
        rejected.require_feasible()


@pytest.mark.parametrize("method", ("rhf", "pbe-rks"))
@pytest.mark.parametrize("native_ecp", (False, True))
def test_deferred_cuda_library_records_the_actual_ecp_owners(
    library: typing.Any,
    basis: BasisSet,
    cuda_layout_library: typing.Any,
    monkeypatch: pytest.MonkeyPatch,
    method: str,
    native_ecp: bool,
) -> None:
    """Implicit and explicit loads retain the same actual sizing provenance."""
    selected = SimpleNamespace(**vars(cuda_layout_library))
    selected.generativeqc_method_from_name = library.generativeqc_method_from_name
    selected.generativeqc_resource_ks_cuda_host_fleet_v1 = (
        library.generativeqc_resource_ks_cuda_host_fleet_v1
    )
    selected.generativeqc_resource_ks_cuda_fleet_v1 = (
        library.generativeqc_resource_ks_cuda_fleet_v1
    )
    if not native_ecp:
        del selected.generativeqc_resource_ecp_workspace_v1

    def load_library(*, device: str) -> typing.Any:
        assert device == "cpu"
        return selected

    monkeypatch.setattr(_native, "load_library", load_library)
    estimate = estimate_hf_resources if method == "rhf" else estimate_ks_resources
    systems = [[("Na", (0, 0, 0)), ("H", (0, 0, 3))]]
    options = {"basis": basis, "method": method, "backend": "cuda"}
    plan = estimate(systems, **options)
    if not native_ecp:
        assert not plan.requests[0].candidates
        assert "selected CUDA library lacks the ECP workspace inventory" in (
            plan.requests[0].unsupported_reason
        )
        controls = json.loads(plan.requests[0].identity.schedule)
        owner = "ecp_inventory" if method == "rhf" else "ecp_host_inventory"
        assert controls[owner] == "unavailable"
        with pytest.raises(NotImplementedError, match="selected CUDA library lacks"):
            plan.require_feasible()
        return
    plan.require_feasible()
    explicit = estimate(systems, library=selected, **options).require_feasible()
    assert plan.requests == explicit.requests
    assert plan.peak_bytes == explicit.peak_bytes
    assert plan.resident_bytes == explicit.resident_bytes
    controls = json.loads(plan.requests[0].identity.schedule)
    expected = "native-ecp-v1" if native_ecp else "portable-metadata-v1"
    if method == "rhf":
        assert controls["ecp_inventory"] == expected
    else:
        assert controls["ecp_host_inventory"] == expected
        assert controls["ecp_device_inventory"] == expected


@pytest.mark.parametrize("method", ("rhf", "uhf", "pbe-rks", "pbe-uks"))
@pytest.mark.parametrize("host_owner", ("current", "phase-only", "portable"))
def test_public_plans_route_ecp_independently_of_enclosing_inventory(
    library: typing.Any,
    basis: BasisSet,
    monkeypatch: pytest.MonkeyPatch,
    method: str,
    host_owner: str,
) -> None:
    """HF refuses incomplete owners; KS keeps its separately scoped behavior."""
    hidden = set()
    if method in ("pbe-rks", "pbe-uks"):
        # Exercise the ordinary fleet, not the separately qualified dense force owner.
        hidden.add("generativeqc_resource_ks_cpu_force_fleet_v1")
    if host_owner != "current":
        hidden.add("generativeqc_resource_hf_cpu_fleet_v1")
        hidden.add("generativeqc_resource_ks_cpu_fleet_v1")
        hidden.add("generativeqc_resource_ks_cpu_fleet_v2")
    if host_owner == "portable":
        hidden.update(
            (
                "generativeqc_resource_hf_cpu_host_v1",
                "generativeqc_resource_ks_cpu_host_v1",
            )
        )

    class LibraryView:
        def __init__(self, *, legacy_ecp: bool = False) -> None:
            self.legacy_ecp = legacy_ecp

        def __getattr__(self, name: str) -> typing.Any:
            if name in hidden or (
                self.legacy_ecp and name == "generativeqc_resource_ecp_workspace_v1"
            ):
                raise AttributeError(name)
            return getattr(library, name)

    unrestricted = method in ("uhf", "pbe-uks")
    options = {
        "basis": basis,
        "method": method,
        "charges": [int(unrestricted), 0],
        "multiplicities": [2 if unrestricted else 1, 1],
    }
    systems = [
        [("Na", (0, 0, 0)), ("H", (0, 0, 3))],
        [("H", (0, 0, -0.7)), ("H", (0, 0, 0.7))],
    ]
    if method in ("pbe-rks", "pbe-uks"):
        selected = LibraryView()
        if host_owner != "current":
            incomplete = estimate_ks_resources(systems, library=selected, **options)
            with pytest.raises(NotImplementedError, match="CPU KS fleet inventory"):
                incomplete.require_feasible()
            return

        incomplete = estimate_ks_resources(
            systems, library=LibraryView(legacy_ecp=True), **options
        )
        assert not incomplete.requests[0].candidates
        with pytest.raises(NotImplementedError, match="CPU KS ECP workspace inventory"):
            incomplete.require_feasible()
        offline = estimate_ks_resources(systems, **options).require_feasible()
        native = estimate_ks_resources(
            systems, library=selected, **options
        ).require_feasible()
        assert (native.peak_bytes, native.resident_bytes) == (
            offline.peak_bytes,
            offline.resident_bytes,
        )
        assert native.identity != offline.identity
        assert (
            json.loads(native.requests[0].identity.schedule)["ecp_host_inventory"]
            == "native-ecp-v1"
        )
        cap = native.peak_bytes["host"]
        for budget, expected in ((cap, "feasible"), (cap - 1, "infeasible")):
            plan = estimate_ks_resources(
                systems,
                library=selected,
                budget=ResourceBudget(host_bytes=budget),
                **options,
            )
            assert plan.status == expected
        return

    estimate = (
        estimate_hf_resources if method in ("rhf", "uhf") else estimate_ks_resources
    )
    if method in ("rhf", "uhf"):
        incomplete = estimate(systems, library=LibraryView(legacy_ecp=True), **options)
        with pytest.raises(
            NotImplementedError, match="CPU HF (ECP workspace|fleet) inventory"
        ):
            incomplete.require_feasible()
        if host_owner != "current":
            return
        legacy = estimate(systems, **options)
    else:
        legacy = estimate(systems, library=LibraryView(legacy_ecp=True), **options)
    legacy.require_feasible()

    def forbidden(*args: typing.Any, **kwargs: typing.Any) -> typing.NoReturn:
        pytest.fail("production ECP inventory retried portable policy")

    monkeypatch.setattr(resources_hf, "_portable_ecp_workspace", forbidden)
    native = estimate(systems, library=LibraryView(), **options).require_feasible()
    assert native.peak_bytes == legacy.peak_bytes
    assert native.resident_bytes == legacy.resident_bytes
    assert native.identity != legacy.identity
    owner = "ecp_inventory" if method in ("rhf", "uhf") else "ecp_host_inventory"
    assert json.loads(native.requests[0].identity.schedule)[owner] == "native-ecp-v1"
    assert (
        json.loads(legacy.requests[0].identity.schedule)[owner]
        == "portable-metadata-v1"
    )
    exact = ResourceBudget(host_bytes=native.peak_bytes["host"])
    assert (
        estimate(systems, library=LibraryView(), budget=exact, **options).status
        == "feasible"
    )
    below = ResourceBudget(host_bytes=native.peak_bytes["host"] - 1)
    assert (
        estimate(systems, library=LibraryView(), budget=below, **options).status
        == "infeasible"
    )
