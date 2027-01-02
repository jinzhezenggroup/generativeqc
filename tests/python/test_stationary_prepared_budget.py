"""Resident reuse must obey each call's admission caps before any device work."""

import inspect
from collections.abc import Iterator
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
from generative_compiler.common.prepared_execution import PreparedArtifactBinding
from generative_compiler.common.provenance import canonical_hash
from generativeqc import _stationary_cuda_prepared as runtime


def test_shared_tensor_artifact_is_bound_once_without_hiding_collisions() -> None:
    first = SimpleNamespace(metadata={"key": "shared", "binary_sha256": "same"})
    second = SimpleNamespace(metadata={"key": "shared", "binary_sha256": "same"})
    other = SimpleNamespace(metadata={"key": "other", "binary_sha256": "other"})
    assert runtime._unique_prepared_artifacts((first, second, other)) == (
        first,
        other,
    )
    conflicting = SimpleNamespace(
        metadata={"key": "shared", "binary_sha256": "different"}
    )
    with pytest.raises(ValueError, match="conflicting binaries"):
        runtime._unique_prepared_artifacts((first, conflicting))


@pytest.mark.parametrize(
    "failure", ("artifact-collision", "lease-install", "force-memory", "ecp-overlap")
)
def test_prepared_artifact_resources_close_when_publication_fails(
    monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    """Refuse before allocation, or close acquired owners when publication fails."""
    owner = runtime.PreparedStationaryCudaExecution()
    monkeypatch.setattr(owner, "_request", lambda **_kwargs: object())
    monkeypatch.setattr(runtime, "_layout", lambda _basis: (None, None, (), None))
    monkeypatch.setattr(runtime, "_component_mode", lambda _expansions: False)
    monkeypatch.setattr(
        runtime, "stationary_runtime_sources", lambda _plan, **_kwargs: ()
    )
    stationary = SimpleNamespace(metadata={"key": "a" * 64, "binary_sha256": "b" * 64})
    grid = SimpleNamespace(
        metadata={
            "key": "a" * 64 if failure == "artifact-collision" else "c" * 64,
            "binary_sha256": "d" * 64,
        }
    )
    monkeypatch.setattr(
        runtime,
        "compile_stationary_cuda",
        lambda *_a, **_kw: (
            pytest.fail("compilation before force-memory admission")
            if failure == "force-memory"
            else stationary
        ),
    )
    monkeypatch.setattr(runtime, "compile_grid", lambda *_a, **_kw: grid)

    events: list[str] = []
    memory_requests: list[int] = []

    def prepare_force_memory(size: int) -> dict[str, int]:
        events.append("force-memory")
        memory_requests.append(size)
        if failure == "force-memory":
            raise RuntimeError("injected force-memory refusal")
        return {"requested_bytes": size}

    @contextmanager
    def resource(name: str) -> Iterator[SimpleNamespace]:
        events.append(f"enter:{name}")
        try:
            yield SimpleNamespace()
        finally:
            events.append(f"exit:{name}")

    monkeypatch.setattr(runtime, "CudaGrid", lambda *_a, **_kw: resource("grid"))
    monkeypatch.setattr(runtime, "_CudaSources", lambda *_a, **_kw: resource("sources"))

    if failure == "lease-install":

        def reject_install(*_args: object, **_kwargs: object) -> None:
            raise RuntimeError("injected lease installation failure")

        monkeypatch.setattr(owner._lease, "install", reject_install)

    error, message = {
        "artifact-collision": (ValueError, "conflicting binaries"),
        "lease-install": (RuntimeError, "injected lease"),
        "force-memory": (RuntimeError, "injected force-memory refusal"),
        "ecp-overlap": (ValueError, "device budget exceeded"),
    }[failure]
    with pytest.raises(error, match=message):
        owner.ensure(
            state=SimpleNamespace(
                _source=SimpleNamespace(cuda_prepare_force_memory=prepare_force_memory)
            ),
            basis=SimpleNamespace(identity="geometry", natom=1, nao=1),
            contract=SimpleNamespace(),
            plan=SimpleNamespace(spin_blocks=1, range_exchange_sources=()),
            tensor_plans={},
            compiler=SimpleNamespace(target=SimpleNamespace()),
            cache="unused",
            requests=(),
            functional=0,
            ecp=failure == "ecp-overlap",
            device=0,
            spec=SimpleNamespace(partition_iterations=1),
            grid_plan=SimpleNamespace(
                peak_bytes=1, allocation_bytes=1, active_ao_capacity=None
            ),
            source_bytes=1,
            tile_points=8,
            primitive_tile=16,
            integral_terms=2,
            page_work_budget=64,
            max_device_bytes=100,
            max_host_bytes=100,
            host_bound=1,
            ecp_workspace=99 if failure == "ecp-overlap" else 0,
        )

    if failure == "ecp-overlap":
        assert not memory_requests and not events
        assert owner._lease.contract is None
        return
    assert memory_requests == [100]
    assert events == ["force-memory"] + (
        []
        if failure == "force-memory"
        else ["enter:grid", "enter:sources", "exit:sources", "exit:grid"]
    )
    assert owner._stack is None
    assert owner._lease.contract is None


@pytest.mark.parametrize(
    "failed,changed", [(False, False), (False, True), (True, False)]
)
@pytest.mark.parametrize("device_budget", [30, 45])
def test_retained_host_budget_is_rechecked_before_rebind(
    monkeypatch: pytest.MonkeyPatch, failed: bool, changed: bool, device_budget: int
) -> None:
    monkeypatch.setattr(runtime, "_basis_topology_identity", lambda basis: "topology")
    memory_requests = []
    source = SimpleNamespace(
        backend="cuda",
        cuda_prepare_force_memory=lambda size: (
            memory_requests.append(size) or {"requested_bytes": size}
        ),
    )
    identity = SimpleNamespace(
        method="pbe-rks", functional_identity="xc", regularization_identity="reg"
    )
    state = SimpleNamespace(identity=identity, _source=source)
    spec = SimpleNamespace(partition_iterations=3)
    target = SimpleNamespace(to_payload=dict)
    owner = runtime.PreparedStationaryCudaExecution()
    owner._bound_basis_identity = "old"
    owner.artifacts = ()
    owner.sources = SimpleNamespace(
        rebind_geometry=lambda basis: pytest.fail("rebind before admission")
    )
    owner.grid = SimpleNamespace(
        _rebind_centers=lambda centers: pytest.fail("grid rebind before admission")
    )
    basis = SimpleNamespace(
        identity="new" if changed else "old",
        packed=[],
        natom=0,
        nao=0,
    )
    kwargs = {
        "state": state,
        "basis": basis,
        "contract": SimpleNamespace(family="gga", spin="unpolarized"),
        "plan": SimpleNamespace(identity="plan"),
        "tensor_plans": {},
        "compiler": SimpleNamespace(target=target),
        "cache": "unused",
        "requests": (),
        "functional": 1,
        "ecp": False,
        "device": 0,
        "spec": spec,
        "grid_plan": SimpleNamespace(
            allocation_bytes=10, peak_bytes=10, active_ao_capacity=None
        ),
        "source_bytes": 20,
        "tile_points": 4,
        "primitive_tile": 5,
        "integral_terms": 6,
        "page_work_budget": 7,
        "max_device_bytes": device_budget,
        "max_host_bytes": 99,
        "host_bound": 80,
    }
    request = owner._request(
        state=state,
        basis=basis,
        contract=kwargs["contract"],
        plan=kwargs["plan"],
        tensor_plans=kwargs["tensor_plans"],
        target=target,
        aot_directory=None,
        native_grid_library=None,
        ecp=False,
        device=0,
        spec=spec,
        grid_plan=kwargs["grid_plan"],
        source_bytes=20,
        tile_points=4,
        primitive_tile=5,
        integral_terms=6,
        page_work_budget=7,
    )
    pruned_request = owner._request(
        **{
            name: value
            for name, value in kwargs.items()
            if name in inspect.signature(owner._request).parameters
        },
        target=target,
        aot_directory=None,
        native_grid_library=None,
        integral_derivatives=False,
    )
    assert pruned_request.scientific_identity == request.scientific_identity
    assert pruned_request.schedule_identity != request.schedule_identity
    mixed_request = owner._request(
        **{
            name: value
            for name, value in kwargs.items()
            if name in inspect.signature(owner._request).parameters
        },
        target=target,
        aot_directory=None,
        native_grid_library=None,
        fp32_semilocal_geometry=True,
    )
    assert mixed_request.scientific_identity == request.scientific_identity
    assert mixed_request.schedule_identity != request.schedule_identity
    owner._lease.install(
        request,
        (
            PreparedArtifactBinding(
                canonical_hash("artifact-key"), canonical_hash("artifact-binary")
            ),
        ),
        host_bytes=100,
        device_bytes=30,
    )
    if failed:
        owner._lease.mark_failure()
    with pytest.raises(ValueError, match="host budget"):
        owner.ensure(**kwargs)
    assert memory_requests == []
    # An admission failure must leave an unchanged compatible owner reusable.
    if owner._lease.failed:
        owner._lease.mark_refresh()
    kwargs["basis"] = SimpleNamespace(identity="old", packed=[], natom=0, nao=0)
    kwargs["max_host_bytes"] = 100
    owner.ensure(**kwargs)
    assert owner._bound_basis_identity == "old"
    assert memory_requests == [device_budget - 30]
    assert owner.force_memory == {"requested_bytes": device_budget - 30}

    def refuse_force_memory(_size: int) -> dict[str, int]:
        raise RuntimeError("injected replay memory refusal")

    source.cuda_prepare_force_memory = refuse_force_memory
    with pytest.raises(RuntimeError, match="injected replay memory refusal"):
        owner.ensure(**kwargs)
    assert owner._bound_basis_identity == "old"
