"""Prepared execution lifecycle, artifact leases, and metric deltas for stationary CUDA."""

from __future__ import annotations

import os
import threading
import typing
from contextlib import ExitStack, contextmanager
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
from generative_compiler.common.execution import CompiledExecutionIdentity
from generative_compiler.common.prepared_execution import (
    PreparedArtifactBinding,
    PreparedExecutionLease,
    PreparedExecutionMismatch,
    PreparedExecutionRequest,
)
from generative_compiler.common.provenance import canonical_hash, file_hash
from generative_compiler.tensor.cuda_execute import PreparedCuda, compile_cuda
from generativeqc_compiler.dft.cuda import (
    CudaGrid,
    NativeGridLibrary,
)
from generativeqc_compiler.dft.cuda import (
    compile_cuda as compile_grid,
)
from generativeqc_compiler.integral.first_derivative_schedule import (
    CUDA_REQUESTS_PER_UNIT,
    cached_derivative_cuda_source,
)
from generativeqc_compiler.method.stationary_cuda import (
    QUALIFIED_SPD_COMPONENTS,
    compile_stationary_cuda,
    load_stationary_aot_artifact,
    stationary_runtime_sources,
)
from generativeqc_compiler.method.stationary_resources import (
    stationary_cuda_requires_native_integrals,
)

from ._stationary_cuda_policies import (
    _BECKE_ANALYTIC_COUNTER_NAMES,
    _BECKE_PHASE_COUNTER_NAMES,
    _basis_topology_identity,
    _component_domain,
    _component_mode,
    _ExclusiveWallTimeline,
    _layout,
    _resolve_restricted_point_policy,
    _stationary_density_jet_count,
)
from ._stationary_cuda_sources import _CudaSources


def _stationary_source_cache_enabled() -> bool:
    """Allow a diagnostic no-source-cache fallback without changing binary reuse."""
    value = os.environ.get("GENERATIVEQC_STATIONARY_SOURCE_CACHE", "1")
    if value not in ("0", "1"):
        raise ValueError("GENERATIVEQC_STATIONARY_SOURCE_CACHE must be 0 or 1")
    return value == "1"


def _native_grid_artifact(library: typing.Any, architecture: str) -> NativeGridLibrary:
    """Defer native-build identity to the admitted grid owner that consumes it.

    No expected digest is supplied by this route. The owner hashes the complete
    current binary before loading; ordinary compiled artifacts remain verified
    against their externally supplied digest. Prepared owners retain the bound
    artifact and rehash it on geometry refresh exactly as before.
    """
    return NativeGridLibrary(Path(library).resolve(), architecture)


def _unique_prepared_artifacts(
    artifacts: tuple[typing.Any, ...],
) -> tuple[typing.Any, ...]:
    """Bind shared compiled kernels once while keeping each tensor slot separate."""
    unique: dict[str, typing.Any] = {}
    for artifact in artifacts:
        key = artifact.metadata["key"]
        previous = unique.get(key)
        if previous is not None:
            if previous.metadata["binary_sha256"] != artifact.metadata["binary_sha256"]:
                raise ValueError(
                    "stationary CUDA artifact key has conflicting binaries"
                )
            continue
        unique[key] = artifact
    return tuple(unique.values())


class PreparedStationaryCudaTopologyMismatch(ValueError):
    """Retained execution is incompatible with the requested scientific topology."""


def _prepare_force_memory(
    source: typing.Any, additional_device_bytes: int
) -> dict[str, int]:
    """Ask the authenticated SCF owner for room before force allocations begin."""
    prepare = getattr(source, "cuda_prepare_force_memory", None)
    return prepare(additional_device_bytes) if callable(prepare) else {}


class PreparedStationaryCudaExecution:
    """Retain method-owned CUDA resources behind the shared prepared-region lease."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._stack: ExitStack | None = None
        self._lease = PreparedExecutionLease()
        self.preparation_seconds = 0.0
        self._resident_ao_maps = None
        self._resident_ao_map_key = None
        self._attempt_source_metrics = None

    @property
    def identity(self) -> str | None:
        return self._lease.identity

    @property
    def host_bound(self) -> int:
        contract = self._lease.contract
        return 0 if contract is None else contract.host_bytes

    @property
    def device_peak_bound(self) -> int:
        contract = self._lease.contract
        return 0 if contract is None else contract.device_bytes

    def _request(
        self,
        *,
        state: typing.Any,
        basis: typing.Any,
        contract: typing.Any,
        plan: typing.Any,
        tensor_plans: typing.Any,
        target: typing.Any,
        aot_directory: typing.Any,
        native_grid_library: typing.Any,
        ecp: bool,
        device: int,
        spec: typing.Any,
        grid_plan: typing.Any,
        source_bytes: int,
        tile_points: int,
        primitive_tile: int,
        integral_terms: int,
        page_work_budget: int,
        ecp_workspace: int = 0,
        resident_ao_cutoff: float | None = None,
        resident_ao_cache_bytes: int = 0,
        resident_ao_producer: str = "sampled-jets",
        resident_ao_max_active_fraction: float = 1.0,
        integral_derivatives: bool = True,
        fp32_semilocal_geometry: bool = False,
    ) -> PreparedExecutionRequest:
        topology = _basis_topology_identity(basis)
        scientific_identity = canonical_hash(
            {
                "plan": plan.identity,
                "method": state.identity.method,
                "family": contract.family,
                "spin": contract.spin,
                "ecp": ecp,
                "topology": topology,
                "backend": state._source.backend,
                "functional": state.identity.functional_identity,
                "regularization": state.identity.regularization_identity,
                "ecp_model": repr(
                    (state._source.ecp_cores, state._source.ecp_terms)
                    if ecp
                    else ("all-electron",)
                ),
                "grid_spec": repr(spec),
            }
        )
        schedule_identity = canonical_hash(
            {
                "partition_iterations": spec.partition_iterations,
                "tile_points": tile_points,
                "primitive_tile": primitive_tile,
                "integral_terms": integral_terms,
                "primitive_page_work_budget": page_work_budget,
                "primitive_integral_derivatives": integral_derivatives,
                "fp32_semilocal_geometry": fp32_semilocal_geometry,
                "pbe0_restricted_point": _resolve_restricted_point_policy(),
                "grid_allocation_bytes": grid_plan.allocation_bytes,
                "grid_features_only": getattr(grid_plan, "features_only", False),
                "resident_ao_cutoff": resident_ao_cutoff,
                "resident_ao_cache_bytes": resident_ao_cache_bytes,
                "resident_ao_producer": resident_ao_producer,
                "resident_ao_max_active_fraction": resident_ao_max_active_fraction,
                "tensor_plans": [
                    (name, value.identity)
                    for name, value in sorted(tensor_plans.items())
                ],
                "aot_directory": (
                    None
                    if aot_directory is None
                    else str(Path(aot_directory).resolve())
                ),
                "native_grid_library": (
                    None
                    if native_grid_library is None
                    else str(Path(native_grid_library).resolve())
                ),
            }
        )
        workspace_identity = canonical_hash(
            {
                "grid_peak_bytes": grid_plan.peak_bytes,
                "source_bytes": source_bytes,
                "ecp_workspace": ecp_workspace,
                "tensor": [
                    (name, value.peak_bytes, value.host_bytes)
                    for name, value in sorted(tensor_plans.items())
                ],
            }
        )
        return PreparedExecutionRequest(
            "stationary-dft-cuda",
            scientific_identity,
            canonical_hash(target.to_payload()),
            schedule_identity,
            workspace_identity,
            device=device,
        )

    def ensure(
        self,
        *,
        state: typing.Any,
        basis: typing.Any,
        contract: typing.Any,
        plan: typing.Any,
        tensor_plans: typing.Any,
        compiler: typing.Any,
        cache: typing.Any,
        aot_directory: typing.Any = None,
        native_grid_library: typing.Any = None,
        target: typing.Any = None,
        requests: typing.Any,
        functional: int,
        ecp: bool,
        device: int,
        spec: typing.Any,
        grid_plan: typing.Any,
        source_bytes: int,
        tile_points: int,
        primitive_tile: int,
        integral_terms: int,
        page_work_budget: int,
        max_device_bytes: int,
        max_host_bytes: int,
        host_bound: int,
        ecp_workspace: int = 0,
        profile_device: bool = False,
        resident_ao_cutoff: float | None = None,
        resident_ao_cache_bytes: int = 0,
        resident_ao_producer: str = "sampled-jets",
        resident_ao_max_active_fraction: float = 1.0,
        integral_derivatives: bool = True,
        fp32_semilocal_geometry: bool = False,
    ) -> None:
        if self._lease.closed:
            raise RuntimeError("prepared stationary CUDA execution is closed")
        if self._lease.running:
            raise RuntimeError("prepared stationary CUDA execution is running")
        if not integral_derivatives and (
            aot_directory is not None
            or ecp
            or requests != (("nuclear", ()),)
            or not stationary_cuda_requires_native_integrals(
                atoms=basis.natom, aos=basis.nao, primitives=basis.nprimitive
            )
        ):
            raise ValueError(
                "pruned primitive roots require mandatory native JIT sources"
            )
        target = compiler.target if target is None else target
        request = self._request(
            state=state,
            basis=basis,
            contract=contract,
            plan=plan,
            tensor_plans=tensor_plans,
            target=target,
            aot_directory=aot_directory,
            native_grid_library=native_grid_library,
            ecp=ecp,
            device=device,
            spec=spec,
            grid_plan=grid_plan,
            source_bytes=source_bytes,
            tile_points=tile_points,
            primitive_tile=primitive_tile,
            integral_terms=integral_terms,
            page_work_budget=page_work_budget,
            ecp_workspace=ecp_workspace,
            resident_ao_cutoff=resident_ao_cutoff,
            resident_ao_cache_bytes=resident_ao_cache_bytes,
            resident_ao_producer=resident_ao_producer,
            resident_ao_max_active_fraction=resident_ao_max_active_fraction,
            integral_derivatives=integral_derivatives,
            fp32_semilocal_geometry=fp32_semilocal_geometry,
        )
        if self._lease.contract is not None:
            try:
                self._lease.require(
                    request,
                    max_host_bytes=max_host_bytes,
                    max_device_bytes=max_device_bytes,
                )
            except PreparedExecutionMismatch as error:
                raise PreparedStationaryCudaTopologyMismatch(
                    "stationary CUDA prepared execution topology changed"
                ) from error
            if getattr(self.sources, "profile_device", False) != profile_device:
                raise PreparedStationaryCudaTopologyMismatch(
                    "stationary CUDA prepared profiling mode changed"
                )
            # Replays retain their force arenas. Only remaining transient work
            # competes with optional SCF values in this phase.
            self.force_memory = _prepare_force_memory(
                state._source, max(0, max_device_bytes - self.device_peak_bound)
            )
            if (
                basis.identity != self._bound_basis_identity
                or self._lease.needs_refresh
            ):
                if any(
                    file_hash(artifact.library) != artifact.metadata["binary_sha256"]
                    for artifact in self.artifacts
                ):
                    raise ValueError("stationary CUDA prepared artifact hash mismatch")
                self.sources.rebind_geometry(basis)
                self._resident_ao_maps = None
                self._resident_ao_map_key = None
                self.grid._rebind_centers(
                    np.ascontiguousarray(
                        basis.packed[: 3 * basis.natom].reshape(basis.natom, 3)
                    )
                )
                self._bound_basis_identity = basis.identity
                self._lease.mark_refresh()
            return

        tensor_peak = sum(value.peak_bytes for value in tensor_plans.values())
        # ECP executes while the prepared grid/source/tensor arenas are live.
        device_peak_bound = (
            grid_plan.peak_bytes + source_bytes + tensor_peak + ecp_workspace
        )
        if resident_ao_producer in {
            "pre-ao-envelope-native-csr",
            "exact-jets-native-bitmask",
        }:
            device_peak_bound += resident_ao_cache_bytes
        if device_peak_bound > max_device_bytes:
            raise ValueError("prepared stationary CUDA device budget exceeded")
        retained_host = host_bound + sum(
            value.host_bytes for value in tensor_plans.values()
        )
        if retained_host > max_host_bytes:
            raise ValueError("prepared stationary CUDA host budget exceeded")

        self.force_memory = _prepare_force_memory(state._source, max_device_bytes)
        started = perf_counter()
        cache = Path(cache)
        _, _, expansions, _ = _layout(basis)
        component_mode = integral_derivatives and _component_mode(expansions)
        stationary_artifact = (
            compile_stationary_cuda(
                lambda: cached_derivative_cuda_source(
                    requests,
                    cache=cache,
                    target=compiler.target,
                    component_domain=_component_domain(expansions)
                    if component_mode
                    else None,
                    enabled=_stationary_source_cache_enabled(),
                ),
                functional=functional,
                plan=plan,
                iterations=spec.partition_iterations,
                compiler=compiler,
                cache=cache,
                primitive_shard_width=CUDA_REQUESTS_PER_UNIT
                if component_mode
                else None,
                cache_generated_sources=_stationary_source_cache_enabled(),
                include_external=bool(plan.range_exchange_sources),
            )
            if aot_directory is None or ecp
            else load_stationary_aot_artifact(
                aot_directory,
                functional=functional,
                spin=contract.spin,
                plan=plan,
                architecture=target.architecture,
                iterations=spec.partition_iterations,
                component_domain=(QUALIFIED_SPD_COMPONENTS if component_mode else None),
            )
        )
        grid_artifact = (
            compile_grid(compiler, cache)
            if native_grid_library is None
            else _native_grid_artifact(native_grid_library, target.architecture)
        )
        tensor_artifacts = {
            name: compile_cuda(value, compiler, cache)
            for name, value in tensor_plans.items()
        }
        stack = ExitStack()
        try:
            source_names = stationary_runtime_sources(
                plan, include_external=bool(plan.range_exchange_sources)
            )
            needs_first = _stationary_density_jet_count(functional) > 1
            # Register the borrowed grid owner first so ExitStack closes the
            # stationary consumer before destroying the CUDA stream it borrows.
            grid = stack.enter_context(
                CudaGrid(
                    basis,
                    grid_artifact,
                    order=2 if needs_first else 1,
                    tile_points=tile_points,
                    budget_bytes=grid_plan.peak_bytes,
                    device_id=device,
                    active_ao_capacity=grid_plan.active_ao_capacity,
                    features_only=getattr(grid_plan, "features_only", False),
                    ingredients=(
                        ("rho", "gradient", "tau") if needs_first else ("rho",)
                    ),
                )
            )
            if isinstance(grid_artifact, NativeGridLibrary):
                grid_artifact = grid.artifact
            sources = stack.enter_context(
                _CudaSources(
                    basis,
                    stationary_artifact,
                    compiler,
                    device,
                    tile_points,
                    primitive_tile,
                    source_bytes,
                    spin_blocks=plan.spin_blocks,
                    source_names=source_names,
                    target=target,
                    page_work_budget=page_work_budget,
                    profile_device=profile_device,
                    integral_derivatives=integral_derivatives,
                    fp32_geometry=fp32_semilocal_geometry,
                )
            )
            tensors = {
                name: stack.enter_context(
                    PreparedCuda(value, tensor_artifacts[name], device=device)
                )
                for name, value in tensor_plans.items()
            }
        except Exception:
            stack.close()
            raise
        try:
            artifacts = _unique_prepared_artifacts(
                (
                    stationary_artifact,
                    grid_artifact,
                    *(tensor_artifacts[name] for name in sorted(tensor_artifacts)),
                )
            )
            self._lease.install(
                request,
                tuple(PreparedArtifactBinding.from_artifact(a) for a in artifacts),
                host_bytes=retained_host,
                device_bytes=device_peak_bound,
            )
        except Exception:
            stack.close()
            raise
        self._stack = stack
        self.sources, self.grid, self.tensors = sources, grid, tensors
        self.stationary_plan = plan
        self.tensor_plans = dict(tensor_plans)
        self.grid_plan = grid_plan
        self.stationary_artifact = stationary_artifact
        self.grid_artifact = grid_artifact
        self.tensor_artifacts = tensor_artifacts
        self.artifacts = artifacts
        self._bound_basis_identity = basis.identity
        self.preparation_seconds = perf_counter() - started
        self.compiled_execution_identity = CompiledExecutionIdentity.from_payloads(
            owner="stationary-cuda",
            request={
                "plan": plan.identity,
                "method": state.identity.method,
                "contract": {
                    "family": contract.family,
                    "spin": contract.spin,
                    "ecp": ecp,
                },
                "basis_topology": _basis_topology_identity(basis),
                "source_backend": state._source.backend,
                "functional": state.identity.functional_identity,
                "regularization": state.identity.regularization_identity,
                "grid": asdict(spec),
                "schedule": {
                    "tile_points": tile_points,
                    "primitive_tile": primitive_tile,
                    "integral_terms": integral_terms,
                    "primitive_page_work_budget": page_work_budget,
                    "grid_allocation_bytes": grid_plan.allocation_bytes,
                    "resident_ao_cutoff": resident_ao_cutoff,
                    "resident_ao_cache_bytes": resident_ao_cache_bytes,
                    "geometry_resources": asdict(sources.resources),
                },
                "tensor_plans": tuple(
                    (name, tensor_plans[name].identity) for name in sorted(tensor_plans)
                ),
            },
            artifacts=tuple(
                {
                    "key": artifact.metadata["key"],
                    "binary_sha256": artifact.metadata["binary_sha256"],
                }
                for artifact in self.artifacts
            ),
            runtime={
                "device": device,
                "target": target.to_payload(),
            },
        )

    def _discard_resources(self) -> None:
        """Drain borrowed streams before invalidating a rejected execution.

        Unlike close(), this keeps the public owner reusable for a bounded
        strict retry. Its next ensure() must re-admit and rebuild all resources.
        The caller holds the execution lock and no source may escape this drain.
        """
        self._resident_ao_maps = None
        self._resident_ao_map_key = None
        if self._stack is not None:
            self._stack.close()
            self._stack = None
        self._lease.invalidate()
        self._attempt_source_metrics = None

    def close(self) -> None:
        with self._lock:
            if not self._lease.closed:
                try:
                    self._discard_resources()
                finally:
                    self._lease.close()

    def __enter__(self) -> typing.Any:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __del__(self) -> None:
        if hasattr(self, "_lock"):
            self.close()


@contextmanager
def _tensor_execution(
    prepared: PreparedStationaryCudaExecution | None,
    name: str,
    plan: typing.Any,
    compiler: typing.Any,
    cache: typing.Any,
    device: int,
    artifacts: list[typing.Any],
    timeline: _ExclusiveWallTimeline,
) -> typing.Iterator[PreparedCuda]:
    if prepared is not None:
        yield prepared.tensors[name]
        return
    with timeline.phase("artifact_lookup_compile"):
        artifact = compile_cuda(plan, compiler, cache)
    artifacts.append(artifact)
    with timeline.phase("owner_construction"):
        owner = PreparedCuda(plan, artifact, device=device)
    with owner:
        yield owner


def _metric_delta(after: typing.Any, before: typing.Any) -> typing.Any:
    result = dict(after)
    for name in (
        "h2d_bytes",
        "d2h_bytes",
        "launches",
        "primitive_records",
        "xc_points",
        "grid_pair_visits",
        "task_descriptors",
        "task_batches",
    ):
        result[name] = after[name] - before[name]
    for name in (
        "h2d_calls",
        "d2h_calls",
        "synchronizations",
        "primitive_batches",
        "geometry_batches",
        "center_distance_evaluations",
        "center_geometry_preparations",
        "becke_pair_state_evaluations",
        "becke_zero_seed_points",
        "becke_primal_evaluated_pair_visits",
        "becke_reverse_evaluated_pair_visits",
        "becke_gather_evaluated_incident_visits",
        "becke_elided_primal_pair_panel_write_bytes",
        "becke_elided_reverse_pair_panel_write_bytes",
        "becke_elided_gather_pair_panel_read_bytes",
        "phased_becke_batches",
        "becke_binary_scaled_batches",
        "becke_binary_scaled_points",
        "becke_primitive_batches",
        "becke_primitive_reverse_pair_visits",
        "restricted_point_batches",
        "restricted_point_count",
        "general_point_batches",
        "general_point_count",
        "fp32_geometry_batches",
        "fp32_geometry_points",
        *_BECKE_PHASE_COUNTER_NAMES,
        *_BECKE_ANALYTIC_COUNTER_NAMES,
    ):
        if name in after and name in before:
            result[name] = after[name] - before[name]
    if "device_phase_ms" in after and "device_phase_ms" in before:
        result["device_phase_ms"] = {
            name: value - before["device_phase_ms"][name]
            for name, value in after["device_phase_ms"].items()
        }
    if "becke_phase_ms" in after and "becke_phase_ms" in before:
        result["becke_phase_ms"] = {
            name: value - before["becke_phase_ms"][name]
            for name, value in after["becke_phase_ms"].items()
        }
    return result


def _grid_metric_delta(after: typing.Any, before: typing.Any) -> typing.Any:
    result = dict(after)
    for name in (
        "device_ms",
        "input_ms",
        "output_ms",
        "packing_ms",
        "library_ms",
        "kernel_ms",
    ):
        result[name] = after[name] - before[name]
    if "ao_grid_work" in after and "ao_grid_work" in before:
        result["ao_grid_work"] = {
            name: value - before["ao_grid_work"][name]
            for name, value in after["ao_grid_work"].items()
        }
    return result
