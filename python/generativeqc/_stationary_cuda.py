"""Complete CUDA RKS/UKS gradient diagnostic with explicit host export.

This bounded consumer also supplies qualified public Calculator CUDA forces. Native
CUDA SCF exports its verified D/W frame to the host. Python submits compact AO-tuple
tasks; immutable basis topology and D/W are resident while primitive enumeration,
generated TensorIR source-weight evaluation, derivative contraction, AO/features/XC
work, atom scatter and final source reduction execute on CUDA. No CPU derivative or
interpreter fallback is available.
"""

from __future__ import annotations

import os
import typing
from contextlib import ExitStack, nullcontext
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter
from types import MappingProxyType

import numpy as np
from generative_compiler.common.arrays import immutable
from generative_compiler.common.cuda_adapter import CudaCompilerAdapter
from generative_compiler.common.runtime_domain import (
    RuntimeTaskDomain,
    RuntimeTaskPage,
)
from generativeqc_compiler.dft._generated_native_semilocal import (
    SEMILOCAL_FAMILY_BY_CODE,
)
from generativeqc_compiler.dft.ao_map_plan import ExactAoMapResources
from generativeqc_compiler.dft.cuda import (
    CudaGrid,
    NativeGridLibrary,
)
from generativeqc_compiler.dft.cuda import (
    compile_cuda as compile_grid,
)
from generativeqc_compiler.method.stationary_cuda import (
    compile_stationary_cuda,
    load_stationary_aot_artifact,
    plan_stationary_cuda_primitive_demand,
    stationary_runtime_sources,
)
from generativeqc_compiler.method.stationary_gradient import (
    SCF_POINT_MODEL,
    StationaryGradientPlan,
    StationaryMeanField,
)
from generativeqc_compiler.method.stationary_resources import (
    plan_stationary_cuda_grid_work,
    stationary_cuda_requires_native_integrals,
)

from ._dft_gradient import (
    StationaryDerivativeContract,
    native_ao_geometry_identity,
)
from ._stationary_cpu import DiagnosticStationaryGradient
from ._stationary_cuda_planning import (
    _load_unprepared_stationary_artifacts,
    _plan_stationary_cuda_tile,
    _plan_stationary_optional_ao_schedule,
    _resolve_stationary_grid_residency,
    _resolve_stationary_native_integrals,
    _stationary_ao_map_reserve,
    _stationary_device_ao_map_reserve,
    _stationary_resident_ao_cache,
    _StationaryCudaTileLayout,
    _validate_stationary_cuda_compiler_and_budgets,
)
from ._stationary_cuda_policies import (
    _AUTO_PHASED_BECKE_MIN_ATOMS,
    _DEFAULT_MAX_PRIMITIVE_RECORDS,
    _REGISTERED_STATIONARY_CODES,
    _BoundedStationaryTaskExecutor,
    _component_mode,
    _ExclusiveWallTimeline,
    _Fp32GeometryUnavailable,
    _layout,
)
from ._stationary_cuda_prepared import (
    PreparedStationaryCudaExecution,
    _grid_metric_delta,
    _metric_delta,
    _native_grid_artifact,
    _prepare_force_memory,
    _tensor_execution,
)
from ._stationary_cuda_sources import _CudaSources

if typing.TYPE_CHECKING:
    from generative_compiler.common.cuda_target import CudaTargetInfo


def _assemble_and_reduce_stationary_gradient(
    *,
    sources: _CudaSources,
    state: typing.Any,
    ecp: bool,
    na: int,
    n: int,
    device: int,
    plan: StationaryGradientPlan,
    has_exchange: bool,
    range_only: bool,
    prepared: PreparedStationaryCudaExecution | None,
    grid_plan: typing.Any,
    tensor_plans: typing.Mapping[str, typing.Any],
    source_bytes: int,
    compiler: typing.Any,
    cache: Path,
    artifacts: list[typing.Any],
    timeline: _ExclusiveWallTimeline,
    record_tensor: typing.Callable[[typing.Any, typing.Any], None],
    components: dict[str, np.ndarray],
    native_complete_integrals: bool,
    native_combined_integrals: bool,
    native_integral_components: typing.Any,
    native_shell_full_range: bool,
    shell_full_range: typing.Any,
    ecp_gradient: typing.Any,
    derivatives: typing.Any,
    peak: int,
) -> tuple[np.ndarray, int]:
    """Merge native/ECP gradient components, validate coverage, and reduce total."""
    if native_complete_integrals:
        components["one_electron"] = np.ascontiguousarray(native_integral_components[0])
        components["overlap_pulay"] = np.ascontiguousarray(
            native_integral_components[1]
        )
        if native_combined_integrals:
            components.pop("coulomb", None)
            components.pop("exact_exchange", None)
            components["two_electron"] = np.ascontiguousarray(
                native_integral_components[2]
            )
        else:
            components["coulomb"] = np.ascontiguousarray(native_integral_components[2])
        if range_only:
            # Native rows already contain the primary full-range exchange
            # and its exact LR correction in the plan's SR/LR convention.
            # Never replace either row with an exact full-range derivative.
            for index, source in enumerate(plan.range_exchange_sources, start=3):
                components[source.name] = np.ascontiguousarray(
                    native_integral_components[index]
                )
        elif has_exchange and not native_combined_integrals:
            components["exact_exchange"] = np.ascontiguousarray(
                native_integral_components[3]
            )
        elif not native_combined_integrals and np.any(
            native_integral_components[3] != 0
        ):
            raise RuntimeError(
                "semilocal prepared stationary source published unexpected K"
            )
    elif native_shell_full_range:
        components["coulomb"] = np.ascontiguousarray(shell_full_range[0])
        if has_exchange:
            components["exact_exchange"] = np.ascontiguousarray(shell_full_range[1])
        elif np.any(shell_full_range[1] != 0):
            raise RuntimeError(
                "semilocal Direct shell derivative published unexpected K"
            )
    if ecp_gradient is not None:
        if ecp_gradient.shape != (2, na, 3) or not np.isfinite(ecp_gradient).all():
            raise RuntimeError("invalid compact CUDA ECP gradient")
        components["ecp_local"], components["ecp_nonlocal"] = ecp_gradient
    elif ecp:
        # Full ordered AO-pair contraction; the existing TensorIR supplies
        # spin summation and every scientific weight/reduction on CUDA.
        for k, name in enumerate(("ecp_local", "ecp_nonlocal")):
            tp = tensor_plans[name]
            if prepared is None:
                peak = max(peak, grid_plan.peak_bytes + source_bytes + tp.peak_bytes)
            feeds = {
                "density_left": np.ascontiguousarray(
                    state.density.reshape(plan.spin_blocks, n * n)
                ),
                "integral_derivatives": np.ascontiguousarray(
                    derivatives[k].reshape(3 * na, n * n).T
                ),
            }
            with _tensor_execution(
                prepared, name, tp, compiler, cache, device, artifacts, timeline
            ) as contraction:
                with timeline.phase("tensorir_weight_execution"):
                    result = contraction.execute(feeds)
                record_tensor(result, feeds)
                components[name] = result.outputs["gradient"].reshape(na, 3)
    # Validate actual coverage before the complete reduction. All-electron
    # plan-owned work reduces inside the stationary owner; ECP retains the
    # generated TensorIR sum because its two extra sources are separate owners.
    plan.validate_source_coverage(
        sources=components,
        combined_two_electron=native_combined_integrals,
    )
    if ecp:
        tp = tensor_plans["reduction"]
        if prepared is None:
            peak = max(peak, grid_plan.peak_bytes + source_bytes + tp.peak_bytes)
        with _tensor_execution(
            prepared,
            "reduction",
            tp,
            compiler,
            cache,
            device,
            artifacts,
            timeline,
        ) as reduction:
            with timeline.phase("final_reduction"):
                reduced = reduction.execute(components)
            record_tensor(reduced, components)
            gradient = reduced.outputs["gradient"]
    else:
        with timeline.phase("final_reduction"):
            gradient = sources.reduced()
            if native_complete_integrals:
                gradient = (
                    gradient
                    + components["one_electron"]
                    + components["overlap_pulay"]
                    + components[
                        "two_electron" if native_combined_integrals else "coulomb"
                    ]
                )
                if has_exchange and not native_combined_integrals:
                    gradient = gradient + components["exact_exchange"]
                if range_only:
                    for source in plan.range_exchange_sources:
                        gradient = gradient + components[source.name]
            elif native_shell_full_range:
                gradient = gradient + components["coulomb"]
                if has_exchange:
                    gradient = gradient + components["exact_exchange"]
    return gradient, peak


def _publish_stationary_diagnostic_gradient(
    *,
    state: typing.Any,
    contract: typing.Any,
    ecp: bool,
    n: int,
    device: int,
    plan: StationaryGradientPlan,
    has_exchange: bool,
    range_only: bool,
    requires_native_integrals: bool,
    primitive_demand: typing.Any,
    density: typing.Any,
    gradient: np.ndarray,
    components: dict[str, np.ndarray],
    work: dict[str, typing.Any],
    records: int,
    pair_visits: int,
    grid_work: typing.Any,
    grid_plan: typing.Any,
    artifacts: list[typing.Any],
    artifact: typing.Any,
    grid_artifact: typing.Any,
    timeline: _ExclusiveWallTimeline,
    fp32_semilocal_geometry: bool,
    ecp_gradient: typing.Any,
    ecp_workspace: int,
    derivatives: typing.Any,
    ecp_pair_samples: int,
    max_ecp_pair_samples: int,
    resident_indexed_grid_chunk: bool,
    resident_grid_chunk: bool,
    requested_resident_ao_cutoff: float | None,
    ao_capacity_fallback: str | None,
    resident_ao_cutoff: float | None,
    ao_maps: typing.Any,
    ao_producer: str,
    resident_ao_cache_bytes: int,
    ao_map_reserve: int,
    ao_max_active_fraction: float,
    requested_tile_points: int | None,
    native_complete_integrals: bool,
    native_combined_integrals: bool,
    native_shell_full_range: bool,
    native_integral_resources: typing.Mapping[str, int],
    native_integral_host_reserve: int,
    native_integral_device_peak: int,
    peak: int,
    prepared: PreparedStationaryCudaExecution | None,
    force_memory: typing.Mapping[str, typing.Any],
    max_device_bytes: int,
    max_host_bytes: int,
    tensor_work: dict[str, typing.Any],
    resident_grid_density: typing.Any,
    fixed_task_capacity: int,
    primitive_tile: int,
    max_primitive_records: int,
    task_executions: list[dict[str, typing.Any]],
    host_bound: int,
    use_fitted_integrals: bool,
) -> DiagnosticStationaryGradient:
    """Validate final work counters and assemble immutable DiagnosticStationaryGradient."""
    timeline.switch("publication_validation")
    contract.validate(state)  # Replay/replacement/closure revokes publication.
    if (
        work["primitive_records"] != records
        or work["grid_pair_visits"] != pair_visits
        or work["xc_points"] != grid_work.grid_points
    ):
        raise RuntimeError("CUDA executed work disagrees with admitted source coverage")
    published_gradient = immutable(gradient)
    published_components = MappingProxyType(
        {key: immutable(value) for key, value in components.items()}
    )
    artifacts_record = tuple(
        {
            "library": str(item.library),
            "binary_sha256": item.metadata["binary_sha256"],
            "key": item.metadata["key"],
        }
        for item in artifacts
    )
    timeline.switch("publication_metadata")
    work.update(
        fp32_semilocal_geometry_requested=fp32_semilocal_geometry,
        fp64_geometry_retries=0,
        ecp_provider=(
            "generated-cuda/two-grid/compact-gradient"
            if ecp_gradient is not None
            else "generated-cuda/two-grid/dense-host-export"
            if ecp
            else None
        ),
        ecp_provider_workspace_bound=ecp_workspace,
        ecp_state_export=(
            "one additional live final-state read/validation before CUDA ECP export"
            if derivatives is not None
            else None
        ),
        ecp_derivative_export_bytes=derivatives.nbytes
        if derivatives is not None
        else 0,
        ecp_compact_export_bytes=ecp_gradient.nbytes if ecp_gradient is not None else 0,
        ecp_ordered_pairs=2 * n * n if ecp else 0,
        ecp_quadrature_pair_samples=ecp_pair_samples,
        ecp_pair_sample_budget=max_ecp_pair_samples,
        grid_tile_submit_owner=(
            "native-resident-indexed-window"
            if resident_indexed_grid_chunk
            else "native-resident-window"
            if resident_grid_chunk
            else "python-per-tile"
        ),
        grid_work_plan={
            "schema": "generativeqc.stationary-grid-work.v1",
            **asdict(grid_work),
        },
        resident_ao_selection={
            "schema": "generativeqc.stationary-resident-ao-selection.v1",
            "requested_cutoff": requested_resident_ao_cutoff,
            "capacity_fallback": ao_capacity_fallback,
            "mode": "dense-capacity-fallback"
            if ao_capacity_fallback is not None
            else "disabled"
            if resident_ao_cutoff is None
            else ("dense-no-resident-grid" if ao_maps is None else ao_producer),
            "cutoff": resident_ao_cutoff,
            "cache_budget_requested_bytes": resident_ao_cache_bytes,
            "cache_host_reserve_bytes": ao_map_reserve,
            "cache_device_reserve_bytes": (
                ao_map_reserve
                if ao_producer
                in {"pre-ao-envelope-native-csr", "exact-jets-native-bitmask"}
                else 0
            ),
            "full_ao_capacity": n,
            "derivative_order": grid_plan.order,
            "max_active_fraction": ao_max_active_fraction,
            "work": None if ao_maps is None else ao_maps.work,
        },
        grid_tile_schedule=(
            "budget-auto" if requested_tile_points is None else "explicit"
        ),
        grid_tile_points_requested=requested_tile_points,
        native_integrals_required=requires_native_integrals,
        primitive_integral_roots_retained=primitive_demand.integral_derivatives,
        ordered_pairs=n * n,
        ordered_quartets=(1 + int(has_exchange) + len(plan.range_exchange_sources))
        * n**4,
        exchange_ordered_quartets=(int(has_exchange) + len(plan.range_exchange_sources))
        * n**4,
        full_range_derivative_route=(
            "prepared-native-stationary"
            if native_complete_integrals
            else (
                "prepared-direct-shell"
                if native_shell_full_range
                else "bounded-ao-task"
            )
        ),
        full_range_ao_task_domain_elided=bool(
            native_complete_integrals or native_shell_full_range
        ),
        full_range_shell_sources=(
            ("coulomb", "exact_exchange")
            if (native_complete_integrals or native_shell_full_range) and has_exchange
            else (
                ("coulomb",)
                if native_complete_integrals or native_shell_full_range
                else ()
            )
        ),
        stationary_integral_derivative_route=(
            "prepared-native-ecp-complement"
            if ecp and native_complete_integrals
            else "prepared-native-complete"
            if native_complete_integrals
            else (
                "prepared-shell-two-electron"
                if native_shell_full_range
                else "bounded-ao-task"
            )
        ),
        stationary_native_integral_sources=(
            (
                "one_electron",
                "overlap_pulay",
                "two_electron" if native_combined_integrals else "coulomb",
                *(
                    ("exact_exchange",)
                    if has_exchange and not native_combined_integrals
                    else ()
                ),
                *(source.name for source in plan.range_exchange_sources),
            )
            if native_complete_integrals
            else ()
        ),
        native_integral_resources=dict(native_integral_resources),
        native_range_exchange_sources=tuple(
            source.name for source in plan.range_exchange_sources
        ),
        native_range_work_scope=(
            "independent mixed radial providers; executed quartet counts unavailable"
            if range_only
            else "not requested"
        ),
        native_integral_host_reserve=native_integral_host_reserve,
        additional_device_peak_bound=peak
        + (
            ao_map_reserve
            if prepared is None
            and ao_producer
            in {"pre-ao-envelope-native-csr", "exact-jets-native-bitmask"}
            else 0
        )
        + native_integral_device_peak,
        scf_force_memory=force_memory if prepared is None else prepared.force_memory,
        additional_device_budget=max_device_bytes,
        device_ordinal=device,
        tensor_executions=tensor_work["executions"],
        tensor_work=tensor_work,
        stationary_weight_lowering="generated-tensorir/device-pointwise-v1",
        stationary_weight_plan_identity=plan.identity,
        stationary_weight_programs=(
            dict(artifact.metadata["weight_programs"])
            if artifact.metadata.get("artifact_kind") == "packaged-aot"
            else {
                name: plan.integral_block(name, terms=1).weights.logical_hash
                for name in (
                    "one_electron",
                    "overlap_pulay",
                    "coulomb",
                    *(("exact_exchange",) if has_exchange else ()),
                )
            }
        ),
        stationary_weight_tensor_executions=0,
        stationary_weight_roundtrip_bytes=0,
        stationary_final_reduction=(
            "generated-tensorir-v1"
            if ecp
            else (
                "native-plan-source-device-sum-plus-prepared-integrals-v1"
                if native_complete_integrals
                else (
                    "native-plan-source-device-sum-plus-direct-shell-compose-v1"
                    if native_shell_full_range
                    else (
                        "native-plan-source-device-sum-v1"
                        if has_exchange
                        else "native-seven-source-device-sum-v1"
                    )
                )
            )
        ),
        stationary_state_dw_upload_bytes=(
            0
            if native_complete_integrals
            else state.density.nbytes + state.weighted_density.nbytes
        ),
        grid_density_source=(
            "exact-final-scf-device-binding"
            if resident_grid_density is not None
            else "host-snapshot-density"
        ),
        grid_density_h2d_bytes=(
            0 if resident_grid_density is not None else np.asarray(density).nbytes
        ),
        stationary_task_executor={
            "schema": "generativeqc.stationary-bounded-task-executor.v2",
            "fixed_capacity": fixed_task_capacity,
            "resident_capacity": primitive_tile,
            "page_capacity": primitive_tile,
            "primitive_record_page_budget": max_primitive_records,
            "logical_primitive_records": records,
            "sources": tuple(task_executions),
        },
        additional_host_numeric_bound=(
            host_bound
            if prepared is None
            else prepared.host_bound + (native_integral_host_reserve if ecp else 0)
        ),
        additional_host_budget=max_host_bytes,
        prepared_execution=prepared is not None,
        prepared_execution_identity=None if prepared is None else prepared.identity,
        prepared_execution_reused=(
            False if prepared is None else prepared._lease.executions > 0
        ),
        prepared_execution_index=(
            None if prepared is None else prepared._lease.executions + 1
        ),
        prepared_owner_preparation_seconds=(
            0.0 if prepared is None else prepared.preparation_seconds
        ),
        stationary_source_cache=artifact.metadata.get("source_cache"),
        prepared_geometry_rebinds=(
            0 if prepared is None else prepared._lease.refreshes
        ),
        snapshot_host_bytes=state._source.values.nbytes,
        snapshot_grid_cache_work=dict(state._source.grid_cache_work),
        snapshot_export_work=dict(state._source.export_work),
        snapshot_export="explicit native CUDA final-state export; W/frame validation is host work",
        host_scope=(
            "snapshot validation; bounded geometry scheduling; immutable result copies"
            if native_complete_integrals
            else "snapshot validation; AO task descriptor packing/sorting; one D/W owner upload; final TensorIR reduction; immutable result copies"
        ),
        measurement_profile_enabled=bool(work.get("device_profile_enabled", False)),
        transfer_work={
            "source_h2d_bytes": work["h2d_bytes"],
            "source_d2h_bytes": work["d2h_bytes"],
            "source_h2d_calls": work.get("h2d_calls", 0),
            "source_d2h_calls": work.get("d2h_calls", 0),
            "source_synchronizations": work.get("synchronizations", 0),
            "tensor_h2d_numeric_bytes": tensor_work["h2d_numeric_bytes"],
            "tensor_d2h_bytes": tensor_work["d2h_bytes"],
        },
        stationary_artifact_kind=artifact.metadata.get("artifact_kind", "runtime-jit"),
        stationary_runtime_module_load=True,
        stationary_driver_ptx_jit_possible=artifact.metadata.get(
            "driver_ptx_jit_possible", True
        ),
        stationary_driver_ptx_jit_required=artifact.metadata.get(
            "driver_ptx_jit_required", False
        ),
        grid_artifact_kind=grid_artifact.metadata.get("artifact_kind", "runtime-jit"),
        artifacts=artifacts_record,
    )
    if use_fitted_integrals:
        work["density_fitted_response_resources_included"] = False
        resident_df_one_electron = bool(
            native_integral_resources.get(
                "density_fitted_one_electron_resident_cuda", 0
            )
        )
        work["native_integral_resource_scope"] = (
            "compact-publication-one-electron-and-lazy-lr-derivative-owner"
            if range_only
            else "compact-publication-and-resident-cuda-one-electron"
            if resident_df_one_electron
            else "compact-publication-and-host-one-electron-fallback"
        )
        work["additional_device_peak_bound_scope"] = (
            "stationary-consumer-only; excludes DF-provider response scratch"
        )
        work["transfer_work"]["density_fitted_response_included"] = False
        work["host_scope"] += (
            "; final D/W remain resident for H'/S' contraction"
            if resident_df_one_electron
            else "; retained H'/S' source contraction fallback"
        )
    timeline_record = timeline.finish()
    work.update(
        endpoint_seconds=timeline_record["endpoint_seconds"],
        timeline=timeline_record,
    )
    return DiagnosticStationaryGradient(
        published_gradient,
        published_components,
        plan.identity,
        state.identity,
        MappingProxyType(work),
        execution=(
            "cuda-nine-source"
            if ecp
            else ("cuda-eight-source" if has_exchange else "cuda-seven-source")
        )
        + "/generated-device-stationary-weights-v1",
    )


def _complete_rks_cuda_gradient_diagnostic(
    state: typing.Any,
    basis: typing.Any,
    *,
    compiler: typing.Any,
    cache: typing.Any,
    aot_directory: typing.Any = None,
    native_grid_library: typing.Any = None,
    target: CudaTargetInfo | None = None,
    tile_points: int | None = 256,
    integral_terms: typing.Any = 32,
    primitive_tile: typing.Any = 4096,
    max_device_bytes: typing.Any = 512 << 20,
    max_host_bytes: typing.Any = 256 << 20,
    max_grid_points: typing.Any = 1_000_000,
    max_primitive_records: typing.Any = _DEFAULT_MAX_PRIMITIVE_RECORDS,
    max_grid_pair_visits: typing.Any = 100_000_000,
    max_pending_grid_tiles: typing.Any = 64,
    max_pending_grid_pair_visits: typing.Any = 100_000_000,
    max_ecp_pair_samples: int = 100_000_000,
    prepared: PreparedStationaryCudaExecution | None = None,
    profile_device: bool = False,
    resident_ao_cutoff: float | None = None,
    resident_ao_cache_bytes: int = 16 << 20,
    resident_ao_producer: str = "sampled-jets",
    resident_ao_max_active_fraction: float = 1.0,
    fp32_semilocal_geometry: bool = False,
) -> typing.Any:
    """Consume a current native CUDA RKS/UKS snapshot with every plan source.

    Domain: qualified real FP64 RKS/UKS compositions, native fixed-topology grid and
    distinct noncolliding centers. Enlarged domains require the shared native
    stationary integral owner. No CPKS is required. None for either whole-grid
    work guard admits the finite complete grid, retaining bounded submission
    windows and the unchanged host/device byte budgets.
    None for tile_points uses the shared budget-admitted composite/semilocal
    schedule. An explicit tile is honored or rejected, never silently resized.
    Device ordinal comes only from the opaque native snapshot. CUDA source
    accumulators, grid owner and one TensorIR consumer coexist under the stated
    additional-device budget; the pre-existing SCF owner/export and Python
    objects are reported separately. No claim of full device residency is made.
    Compilation and the selected GPU allocation are explicit.
    Scalar-ECP v5 adds generated CUDA local/nonlocal derivatives and effective
    charges (nine sources). Its small dense export is separately budgeted and
    preserves the checked native two-grid gate. The public wrapper restricts ECP
    force capability to Cartesian/real-spherical s/p records.

    The private FP32 geometry candidate changes only its typed semilocal
    consumer, never the fitted metric/three-center response or final SCF state.
    It requires a current producer proof and reports actual candidate launches.
    It does not itself grant Fast admission. The public policy validates the
    complete fitted model separately; the wrapper owns bounded retry.
    """
    if prepared is not None:
        prepared._attempt_source_metrics = None
    timeline = _ExclusiveWallTimeline()
    contract, ecp, target = _validate_stationary_cuda_compiler_and_budgets(
        state,
        basis,
        compiler=compiler,
        aot_directory=aot_directory,
        native_grid_library=native_grid_library,
        target=target,
        integral_terms=integral_terms,
        primitive_tile=primitive_tile,
        max_device_bytes=max_device_bytes,
        max_host_bytes=max_host_bytes,
        max_primitive_records=max_primitive_records,
        max_ecp_pair_samples=max_ecp_pair_samples,
        fp32_semilocal_geometry=fp32_semilocal_geometry,
        contract_cls=StationaryDerivativeContract,
        geometry_identity_fn=native_ao_geometry_identity,
        compiler_adapter_cls=CudaCompilerAdapter,
    )
    na, n = basis.natom, basis.nao
    requires_native_integrals = stationary_cuda_requires_native_integrals(
        atoms=na, aos=n, primitives=basis.nprimitive
    )
    if requires_native_integrals and (
        ecp
        or not callable(
            getattr(
                state._source,
                "density_fitted_integral_derivatives"
                if bool(getattr(state._source, "density_fitted", False))
                else "cuda_integral_derivatives",
                None,
            )
        )
    ):
        raise NotImplementedError(
            "enlarged stationary CUDA domains require prepared native integral derivatives"
        )
    _, aos, expansions, requests = _layout(basis)
    if ecp and max(int(row[2]) for row in aos) ** 4 > max_primitive_records:
        # Scalar ECP still uses the complete ordered AO quartet fallback. The
        # largest contraction appears on all four legs in that domain; reject
        # its indivisible descriptor before starting the separate ECP provider.
        raise ValueError(
            "stationary CUDA descriptor exceeds primitive page work budget"
        )
    primitive_demand = plan_stationary_cuda_primitive_demand(
        requests,
        component_mode=_component_mode(expansions),
        native_integrals_required=requires_native_integrals,
        packaged=aot_directory is not None and not ecp,
    )
    requests = primitive_demand.requests
    component_mode = primitive_demand.component_mode
    primitive_sum = sum(
        int(row[2]) * len(expansion)
        for row, expansion in zip(aos, expansions, strict=True)
    )
    has_exchange = bool(state._source.method_ir.full_range_exact_exchange)
    records = (
        (1 + int(has_exchange)) * primitive_sum**4
        + (na + 2) * primitive_sum**2
        + na * (na - 1) // 2
    )
    # Keep the frozen whole-force capacity expression above intact for
    # admission/evidence tooling. Production removes this AO^4 contribution
    # from executed primitive work only after the prepared shell source succeeds.
    ao_quartet_primitive_records = (1 + int(has_exchange)) * primitive_sum**4
    ao_pair_primitive_records = (na + 2) * primitive_sum**2
    ao_integral_primitive_records = (
        ao_quartet_primitive_records + ao_pair_primitive_records
    )
    if records > np.iinfo(np.uint64).max:
        raise ValueError("primitive work count exceeds uint64 metric range")
    # Preserve the actual composition; the public selector is only a label.
    method = state._source.method_ir
    plan = StationaryGradientPlan(
        method,
        StationaryMeanField(
            SCF_POINT_MODEL,
            hamiltonian="scalar-semilocal-ecp" if ecp else "all-electron",
        ),
    )
    range_only = bool(plan.range_exchange_sources)
    if range_only and (
        ecp
        or any(name.startswith("nonlocal_") for name in plan.source_names)
        or not bool(getattr(state._source, "density_fitted", False))
    ):
        raise NotImplementedError(
            "range-only CUDA forces require a fitted all-electron plan without NLC"
        )
    source_names = stationary_runtime_sources(plan, include_external=range_only)
    density = state.density if contract.spin == "polarized" else state.density[0]
    if (
        tuple(s for s in plan.source_names if s not in ("ecp_local", "ecp_nonlocal"))
        != source_names
    ):
        raise ValueError(
            "CUDA runtime source coverage differs from StationaryGradientPlan"
        )
    functional = int(state._source.metadata[6])
    if functional not in _REGISTERED_STATIONARY_CODES:
        raise ValueError("native snapshot reported an unknown semilocal functional")
    record = SEMILOCAL_FAMILY_BY_CODE.get(functional)
    if ecp and record is not None and not record["stationary_ecp_gradient"]:
        raise NotImplementedError(
            f"{record['name']} CUDA stationary gradients do not inherit ECP support"
        )
    ingredients = state._source.functional.ingredients
    needs_first = "sigma" in ingredients
    device = int(state._source.metadata[12])

    # Validate the requested optional policy even if indexed capacity is later
    # declined, so fallback cannot conceal a malformed cutoff or cache budget.
    _stationary_ao_map_reserve(
        resident_ao_cutoff, resident_ao_cache_bytes, 0, max_host_bytes
    )
    requested_resident_ao_cutoff = resident_ao_cutoff

    def admit_tile(
        points: int, reserve_active_ao: bool
    ) -> tuple[_StationaryCudaTileLayout, typing.Any]:
        work = plan_stationary_cuda_grid_work(
            atoms=na,
            grid_points=len(state.grid.points),
            tile_points=points,
            max_grid_points=max_grid_points,
            max_grid_pair_visits=max_grid_pair_visits,
            max_pending_tiles=max_pending_grid_tiles,
            max_pending_pair_visits=max_pending_grid_pair_visits,
        )
        layout = _plan_stationary_cuda_tile(
            state,
            basis,
            plan=plan,
            target=target,
            needs_first=needs_first,
            tile_points=points,
            primitive_tile=primitive_tile,
            integral_terms=integral_terms,
            source_names=source_names,
            ecp=ecp,
            max_device_bytes=max_device_bytes,
            max_host_bytes=max_host_bytes,
            max_ecp_pair_samples=max_ecp_pair_samples,
            reserve_active_ao=reserve_active_ao,
            features_only=True,
        )
        # Prepared ECP retains all tensor owners simultaneously. Its later lease
        # admission charges their host storage in addition to the ordinary bound;
        # include that same charge while a smaller candidate can still be tried.
        if (
            prepared is not None
            and layout.host_bound
            + sum(value.host_bytes for value in layout.tensor_plans.values())
            > max_host_bytes
        ):
            raise ValueError("prepared stationary CUDA host budget exceeded")
        return layout, work

    requested_tile_points = tile_points
    from ._cuda_force_resources import expanded_cuda_force_tile

    # Large fitted grids need both a larger AO tile and the phased Becke cache.
    # A larger tile under the original small cap can evict that cache and lose
    # point concurrency. Prefer 1024 only with the larger explicit reservations;
    # the dry admission search still includes every concurrent owner and may
    # shrink the tile. Explicit requests never raise either caller budget.
    large_fitted = (
        na >= _AUTO_PHASED_BECKE_MIN_ATOMS
        and bool(getattr(state._source, "density_fitted", False))
        and callable(getattr(state._source, "stationary_integral_device_reserve", None))
    )
    preferred_tile_points = 512
    direct_candidate = (
        not large_fitted
        and not ecp
        and callable(getattr(state._source, "cuda_integral_derivatives", None))
    )
    if (large_fitted or direct_candidate) and expanded_cuda_force_tile(
        na,
        density_fitted=large_fitted,
        hamiltonian="scalar-semilocal-ecp" if ecp else "all-electron",
        device_bytes=max_device_bytes,
        host_bytes=max_host_bytes,
        library=getattr(state._source, "_library", None),
    ):
        preferred_tile_points = 1024
    elif large_fitted:
        preferred_tile_points = 256
    layout, grid_work, ao_capacity_fallback = _plan_stationary_optional_ao_schedule(
        grid_points=len(state.grid.points),
        tile_points=tile_points,
        admit=admit_tile,
        preferred_tile_points=preferred_tile_points,
        requested_maps=resident_ao_cutoff is not None,
    )
    if ao_capacity_fallback is not None:
        resident_ao_cutoff = None
    grid_plan = layout.grid_plan
    tensor_plans = layout.tensor_plans
    host_bound = layout.host_bound
    native_integral_host_reserve = layout.native_integral_host_reserve
    ecp_workspace = layout.ecp_workspace
    ecp_pair_samples = layout.ecp_pair_samples
    source_resources = layout.source_resources
    tile_points = grid_plan.tile_points
    pair_visits = grid_work.grid_pair_visits
    source_bytes = source_resources.allocation_bytes
    ao_map_reserve = _stationary_ao_map_reserve(
        resident_ao_cutoff,
        resident_ao_cache_bytes,
        host_bound
        + (
            sum(value.host_bytes for value in tensor_plans.values())
            if prepared is not None
            else 0
        ),
        max_host_bytes,
    )
    if type(resident_ao_producer) is not str or resident_ao_producer not in {
        "sampled-jets",
        "pre-ao-envelope",
        "pre-ao-envelope-native-csr",
        "exact-jets-native-bitmask",
    }:
        raise ValueError("unsupported resident AO domain producer")
    if resident_ao_producer in {
        "pre-ao-envelope-native-csr",
        "exact-jets-native-bitmask",
    }:
        # Charge both device storage/staging and the host offset mirror without
        # consuming the already admitted native integral provider's allowance.
        ao_map_reserve = _stationary_device_ao_map_reserve(
            layout, ao_map_reserve, max_device_bytes
        )
    if resident_ao_producer == "exact-jets-native-bitmask":
        ao_map_reserve = ExactAoMapResources(
            n, len(state.grid.points), tile_points
        ).admitted_bytes(ao_map_reserve)
    host_bound += ao_map_reserve
    force_memory = (
        _prepare_force_memory(state._source, max_device_bytes)
        if prepared is None
        else {}
    )
    cache = Path(cache)
    spec = state._source.grid_spec
    if prepared is None:
        artifact, grid_artifact, artifacts = _load_unprepared_stationary_artifacts(
            contract=contract,
            ecp=ecp,
            target=target,
            requests=requests,
            expansions=expansions,
            component_mode=component_mode,
            functional=functional,
            plan=plan,
            range_only=range_only,
            compiler=compiler,
            cache=cache,
            aot_directory=aot_directory,
            native_grid_library=native_grid_library,
            spec=spec,
            timeline=timeline,
            compile_stationary_fn=compile_stationary_cuda,
            load_aot_fn=load_stationary_aot_artifact,
            compile_grid_fn=compile_grid,
            native_grid_artifact_fn=_native_grid_artifact,
        )
    else:
        with timeline.phase("prepared_owner_lookup_or_construction"):
            prepared.ensure(
                state=state,
                basis=basis,
                contract=contract,
                plan=plan,
                tensor_plans=tensor_plans,
                compiler=compiler,
                cache=cache,
                aot_directory=aot_directory,
                native_grid_library=native_grid_library,
                target=target,
                requests=requests,
                functional=functional,
                ecp=ecp,
                device=device,
                spec=spec,
                grid_plan=grid_plan,
                source_bytes=source_bytes,
                tile_points=tile_points,
                primitive_tile=primitive_tile,
                integral_terms=integral_terms,
                page_work_budget=max_primitive_records,
                max_device_bytes=max_device_bytes,
                max_host_bytes=max_host_bytes,
                host_bound=host_bound,
                ecp_workspace=ecp_workspace,
                profile_device=profile_device,
                resident_ao_cutoff=resident_ao_cutoff,
                resident_ao_cache_bytes=ao_map_reserve,
                resident_ao_producer=resident_ao_producer,
                resident_ao_max_active_fraction=resident_ao_max_active_fraction,
                integral_derivatives=primitive_demand.integral_derivatives,
                fp32_semilocal_geometry=fp32_semilocal_geometry,
            )
        artifact = prepared.stationary_artifact
        grid_artifact = prepared.grid_artifact
        artifacts = list(prepared.artifacts)
        prepared._lease.begin(
            prepared._lease.contract.request,
            max_host_bytes=max_host_bytes,
            max_device_bytes=max_device_bytes,
        )
    tensor_work = {
        "executions": 0,
        "h2d_numeric_bytes": 0,
        "d2h_bytes": 0,
        "owned_device_peak_bytes": 0,
        "endpoint_ms": 0.0,
        "device_ms": 0.0,
    }

    def record_tensor(result: typing.Any, feeds: typing.Any) -> None:
        # Aggregate in constant storage; retaining one metrics dictionary per
        # AO quartet block would defeat the bounded diagnostic orchestration.
        tensor_work["executions"] += 1
        tensor_work["h2d_numeric_bytes"] += sum(a.nbytes for a in feeds.values())
        tensor_work["d2h_bytes"] += sum(a.nbytes for a in result.outputs.values()) + 4
        tensor_work["owned_device_peak_bytes"] = max(
            tensor_work["owned_device_peak_bytes"], result.metrics["owned_device_bytes"]
        )
        for name in ("endpoint_ms", "device_ms"):
            tensor_work[name] += result.metrics[name]

    derivatives = ecp_gradient = None
    # Run the checked CUDA provider only after all admission checks pass.
    with timeline.phase("ecp_provider") if ecp else nullcontext():
        if ecp and layout.compact_ecp:
            ecp_gradient = state._source.cuda_ecp_gradient(ecp_workspace)
        elif ecp:
            derivatives = state._source.ecp_derivatives()
    peak = (
        max(ecp_workspace, grid_plan.peak_bytes + source_bytes)
        if prepared is None
        else prepared.device_peak_bound
    )
    if peak > max_device_bytes:
        raise ValueError("stationary additional-device budget exceeded")
    charges = np.asarray(
        [atom.atomic_number for atom in basis.atoms], dtype=np.float64
    ) - np.asarray(state._source.ecp_cores)
    with ExitStack() as stack:
        if prepared is None:
            with timeline.phase("owner_construction"):
                # ExitStack unwinds in reverse: keep the borrowed grid stream
                # alive until the stationary consumer has drained and closed.
                ao = stack.enter_context(
                    CudaGrid(
                        basis,
                        grid_artifact,
                        order=2 if needs_first else 1,
                        tile_points=tile_points,
                        budget_bytes=grid_plan.peak_bytes,
                        device_id=device,
                        active_ao_capacity=grid_plan.active_ao_capacity,
                        features_only=getattr(grid_plan, "features_only", False),
                        # GGA/meta-GGA geometry needs all four D*jet panels; r2SCAN
                        # additionally consumes tau from the same current density.
                        ingredients=("rho", "gradient", "tau")
                        if needs_first
                        else ("rho",),
                    )
                )
                if isinstance(grid_artifact, NativeGridLibrary):
                    grid_artifact = ao.artifact
                    artifacts[1] = grid_artifact
                sources = stack.enter_context(
                    _CudaSources(
                        basis,
                        artifact,
                        compiler,
                        device,
                        tile_points,
                        primitive_tile,
                        source_bytes,
                        spin_blocks=plan.spin_blocks,
                        source_names=source_names,
                        target=target,
                        page_work_budget=max_primitive_records,
                        timeline=timeline,
                        profile_device=profile_device,
                        integral_derivatives=primitive_demand.integral_derivatives,
                        fp32_geometry=fp32_semilocal_geometry,
                    )
                )
            source_before = grid_before = None
        else:
            sources, ao = prepared.sources, prepared.grid
            sources.timeline = timeline
            with timeline.phase("metrics_collection"):
                source_before, grid_before = sources.metrics(), ao.metrics()
            prepared._attempt_source_metrics = source_before
        sources.configure_grid(spec, basis.atoms)
        if profile_device:
            ao.profile_stages()
        (
            native_integral_components,
            native_integral_resources,
            use_fitted_integrals,
            native_combined_integrals,
            native_integral_budget,
            native_integral_host_reserve,
            host_bound,
        ) = _resolve_stationary_native_integrals(
            state=state,
            basis=basis,
            ecp=ecp,
            na=na,
            n=n,
            range_only=range_only,
            prepared=prepared,
            ao_producer=resident_ao_producer,
            ao_map_reserve=ao_map_reserve,
            max_device_bytes=max_device_bytes,
            max_host_bytes=max_host_bytes,
            peak=peak,
            host_bound=host_bound,
            native_integral_host_reserve=native_integral_host_reserve,
            timeline=timeline,
            direct_force_reduction=os.environ.get(
                "GENERATIVEQC_DIRECT_FORCE_REDUCTION", "combined"
            ),
        )
        native_complete_integrals = native_integral_components is not None
        # The mixed decoder includes the lazy LR owner, not just H'/S'
        # staging. Validate and publish the same concurrent-consumer peak.
        native_integral_device_peak = int(
            native_integral_resources.get(
                "mixed_rsh_additional_device_peak_bytes"
                if range_only
                else "one_electron_device_peak_bytes",
                0,
            )
        )
        if (
            use_fitted_integrals
            and native_integral_device_peak > layout.native_geometry_reserve
        ):
            raise RuntimeError(
                "fitted stationary device staging exceeds admitted reserve"
            )
        if ecp and native_integral_device_peak > max(0, native_integral_budget):
            raise RuntimeError("stationary ECP complement exceeds device allowance")
        if (
            not use_fitted_integrals
            and int(native_integral_resources.get("one_electron_host_peak_bytes", 0))
            > native_integral_host_reserve
        ):
            raise RuntimeError(
                "native stationary host staging exceeds admitted reserve"
            )
        if requires_native_integrals and not native_complete_integrals:
            raise NotImplementedError(
                "prepared native integral derivatives are unavailable within the admitted "
                "budget; enlarged stationary CUDA domains cannot use AO-task fallback"
            )
        # The grid needs only the accepted D, regardless of whether the
        # integral provider still needs separately staged host D and W.
        resident_provider = getattr(state._source, "cuda_resident_density", None)
        resident_grid_density = (
            resident_provider() if callable(resident_provider) else None
        )
        with timeline.phase("owner_state_reset"):
            if native_complete_integrals:
                sources.reset_geometry(spec.coincident_tolerance)
            else:
                sources.reset(
                    spec.coincident_tolerance, state.density, state.weighted_density
                )
            if resident_grid_density is None:
                ao.set_density(density)
            else:
                ao.set_density_device(
                    device_id=resident_grid_density.device,
                    alpha=resident_grid_density.alpha,
                    beta=resident_grid_density.beta,
                    matrix_elements=resident_grid_density.matrix_elements,
                    spins=resident_grid_density.spins,
                    source_stream=resident_grid_density.source_stream,
                )
                state._source.check_current()
        shell_full_range = None
        shell_provider = getattr(state._source, "cuda_full_range_derivatives", None)
        if not native_complete_integrals and not ecp and callable(shell_provider):
            with timeline.phase("direct_shell_integral_derivatives"):
                shell_full_range = shell_provider(na)
        native_shell_full_range = shell_full_range is not None
        if native_complete_integrals:
            records -= ao_integral_primitive_records
        elif native_shell_full_range:
            shell_full_range = np.asarray(shell_full_range)
            if (
                shell_full_range.shape != (2, na, 3)
                or not np.isfinite(shell_full_range).all()
            ):
                raise RuntimeError(
                    "prepared Direct shell derivative source returned invalid output"
                )
            records -= ao_quartet_primitive_records
        timeline.switch("python_packing")
        # integral_terms and primitive_tile are admitted independently. A fixed
        # producer must fit both the logical fixed threshold and the resident
        # native descriptor reservoir.
        fixed_task_capacity = min(integral_terms, primitive_tile)
        task_executor = _BoundedStationaryTaskExecutor(
            fixed_capacity=fixed_task_capacity,
            resident_capacity=primitive_tile,
            page_capacity=primitive_tile,
        )
        task_executions: list[dict[str, typing.Any]] = []
        task_sources = (
            ()
            if native_complete_integrals
            else (
                ("one_electron", 2, "kinetic"),
                ("overlap_pulay", 2, "overlap"),
                *(
                    ()
                    if native_shell_full_range
                    else (
                        ("coulomb", 4, "four_center_eri"),
                        *(
                            (("exact_exchange", 4, "four_center_eri"),)
                            if has_exchange
                            else ()
                        ),
                    )
                ),
            )
        )
        for source, rank, operator in task_sources:
            domain = RuntimeTaskDomain.rectangular((n,) * rank)
            source_index = source_names.index(source)
            if getattr(sources, "supports_ordered_ao_tasks", False):
                execution = sources.ordered_ao_tasks(
                    source_index,
                    operator,
                    domain,
                    task_executor,
                    ionic_charges=charges if source == "one_electron" else None,
                )
                task_executions.append(
                    {
                        "source": source,
                        "rank": rank,
                        "submit_owner": "native-ordered-ao",
                        **asdict(execution),
                    }
                )
                continue

            def submit_page(
                page: RuntimeTaskPage,
                *,
                _source_index: int = source_index,
                _operator: str = operator,
                _source: str = source,
            ) -> None:
                sources.integral_page(
                    _source_index,
                    _operator,
                    page.coordinates,
                )
                if _source == "one_electron":
                    for atom in range(na):
                        sources.integral_page(
                            0,
                            "nuclear_attraction",
                            page.coordinates,
                            atom,
                            charges[atom],
                        )

            execution = task_executor.execute_pages(domain, submit_page)
            task_executions.append(
                {
                    "source": source,
                    "rank": rank,
                    **asdict(execution),
                }
            )
            sources.flush()
        # Admission already charges every unordered pair. Keep that count and
        # summation order while native code owns the entire nuclear source.
        sources.nuclear_all(charges)
        grid = state.grid
        resident_grid, points_per_atom, grid_residency = (
            _resolve_stationary_grid_residency(
                state=state,
                basis=basis,
                spec=spec,
                device=device,
                profile_device=profile_device,
            )
        )
        ao_maps = _stationary_resident_ao_cache(
            prepared,
            ao,
            state,
            resident_grid,
            cutoff=resident_ao_cutoff,
            budget_bytes=ao_map_reserve,
            producer=resident_ao_producer,
            max_active_fraction=resident_ao_max_active_fraction,
        )
        resident_grid_chunk = (
            resident_grid is not None
            and ao_maps is None
            and getattr(sources, "supports_resident_grid_chunk", False)
            and getattr(ao, "_supports_dense_stationary_runner", False)
        )
        resident_indexed_grid_chunk = (
            resident_grid is not None
            and getattr(ao_maps, "supports_stationary_window", False)
            and getattr(sources, "supports_resident_indexed_grid_chunk", False)
            and getattr(ao, "_supports_indexed_stationary_runner", False)
        )
        for chunk_begin, chunk_end in grid_work.chunks():
            if resident_grid_chunk or resident_indexed_grid_chunk:
                with timeline.phase("xc_geometry_enqueue"):
                    sources.geometry_resident_grid_chunk(
                        ao,
                        resident_grid,
                        chunk_begin,
                        chunk_end - chunk_begin,
                        points_per_atom,
                        ingredients,
                        functional,
                        ao_maps=ao_maps if resident_indexed_grid_chunk else None,
                    )
                with timeline.phase("xc_geometry_drain"):
                    sources.drain_geometry()
                continue
            with timeline.phase("xc_geometry_enqueue"):
                for begin in range(chunk_begin, chunk_end, tile_points):
                    end = min(begin + tile_points, chunk_end)
                    if resident_grid is not None:
                        point_pointer = resident_grid.points + 3 * begin * 8
                        feature_lease = (
                            ao.feature_task_device_points(
                                point_pointer,
                                end - begin,
                                None,
                                ingredients,
                            )
                            if ao_maps is None
                            else ao_maps.feature_task(
                                ao,
                                ao_maps.domain,
                                begin,
                                end - begin,
                                ingredients,
                            )
                        )
                        with feature_lease as task:
                            task.layout.require_derivative_order(
                                2 if needs_first else 1
                            )
                            sources.geometry_molecular_resident_weights(
                                task,
                                begin,
                                points_per_atom,
                                resident_grid.weights + begin * 8,
                                grid.weights[begin:end] if profile_device else None,
                                resident_grid.atomic_weights + begin * 8,
                                (
                                    state._source.atomic_weights[begin:end]
                                    if profile_device
                                    else None
                                ),
                                functional=functional,
                            )
                    else:
                        with ao.feature_task(
                            grid.points[begin:end],
                            None,
                            ingredients,
                            defer_error_to_consumer=True,
                        ) as task:
                            sources.geometry(
                                task,
                                np.asarray(grid.owners[begin:end], dtype=np.int64),
                                grid.weights[begin:end],
                                state._source.atomic_weights[begin:end],
                                functional=functional,
                            )
            with timeline.phase("xc_geometry_drain"):
                sources.drain_geometry()
        with timeline.phase("source_d2h_publication"):
            components = sources.finish()
        gradient, peak = _assemble_and_reduce_stationary_gradient(
            sources=sources,
            state=state,
            ecp=ecp,
            na=na,
            n=n,
            device=device,
            plan=plan,
            has_exchange=has_exchange,
            range_only=range_only,
            prepared=prepared,
            grid_plan=grid_plan,
            tensor_plans=tensor_plans,
            source_bytes=source_bytes,
            compiler=compiler,
            cache=cache,
            artifacts=artifacts,
            timeline=timeline,
            record_tensor=record_tensor,
            components=components,
            native_complete_integrals=native_complete_integrals,
            native_combined_integrals=native_combined_integrals,
            native_integral_components=native_integral_components,
            native_shell_full_range=native_shell_full_range,
            shell_full_range=shell_full_range,
            ecp_gradient=ecp_gradient,
            derivatives=derivatives,
            peak=peak,
        )
        with timeline.phase("metrics_collection"):
            source_after = sources.metrics()
            grid_after = ao.metrics()
            work = (
                source_after
                if source_before is None
                else _metric_delta(source_after, source_before)
            )
            work["grid_metrics"] = (
                grid_after
                if grid_before is None
                else _grid_metric_delta(grid_after, grid_before)
            )
            work["borrowed_grid_streams"] = tuple(sorted(sources.borrowed_streams))
            work.update(grid_residency)
            work["primitive_pages"] = sources.primitive_pages
            work["primitive_page_peak_records"] = sources.primitive_page_peak_records
            work["primitive_record_page_budget"] = max_primitive_records
            work["bulk_pack_chunks"] = sources.bulk_pack_chunks
            work["bulk_packed_descriptors"] = sources.bulk_packed_descriptors
            work["scalar_packed_descriptors"] = sources.scalar_packed_descriptors
        # A typed cache-allocation failure may retain the exact direct arena.
        # Keep admission/peak accounting conservative, but verify actual storage.
        actual_center_bytes = work["center_geometry_bytes"]
        planned_center_bytes = source_resources.center_geometry_bytes
        planned_phase_bytes = source_resources.phased_becke_bytes
        expected_source_bytes = (
            source_bytes - planned_center_bytes + actual_center_bytes
        )
        if "phased_becke_bytes" in work:
            if work["phased_becke_bytes"] not in (0, planned_phase_bytes):
                raise RuntimeError(
                    "stationary phase allocation disagrees with admitted bytes"
                )
            expected_source_bytes -= planned_phase_bytes - work["phased_becke_bytes"]
        elif planned_phase_bytes:
            if getattr(sources, "phased_becke_supported", True):
                raise RuntimeError("stationary phase allocation metrics missing")
            # This is a known old-ABI fallback, not a zero-filled work counter.
            expected_source_bytes -= planned_phase_bytes
        if (
            actual_center_bytes not in (0, planned_center_bytes)
            or work["owned_device_bytes"] != expected_source_bytes
        ):
            raise RuntimeError("stationary allocation disagrees with admitted bytes")
        timeline.switch("owner_cleanup")
    return _publish_stationary_diagnostic_gradient(
        state=state,
        contract=contract,
        ecp=ecp,
        n=n,
        device=device,
        plan=plan,
        has_exchange=has_exchange,
        range_only=range_only,
        requires_native_integrals=requires_native_integrals,
        primitive_demand=primitive_demand,
        density=density,
        gradient=gradient,
        components=components,
        work=work,
        records=records,
        pair_visits=pair_visits,
        grid_work=grid_work,
        grid_plan=grid_plan,
        artifacts=artifacts,
        artifact=artifact,
        grid_artifact=grid_artifact,
        timeline=timeline,
        fp32_semilocal_geometry=fp32_semilocal_geometry,
        ecp_gradient=ecp_gradient,
        ecp_workspace=ecp_workspace,
        derivatives=derivatives,
        ecp_pair_samples=ecp_pair_samples,
        max_ecp_pair_samples=max_ecp_pair_samples,
        resident_indexed_grid_chunk=resident_indexed_grid_chunk,
        resident_grid_chunk=resident_grid_chunk,
        requested_resident_ao_cutoff=requested_resident_ao_cutoff,
        ao_capacity_fallback=ao_capacity_fallback,
        resident_ao_cutoff=resident_ao_cutoff,
        ao_maps=ao_maps,
        ao_producer=resident_ao_producer,
        resident_ao_cache_bytes=resident_ao_cache_bytes,
        ao_map_reserve=ao_map_reserve,
        ao_max_active_fraction=resident_ao_max_active_fraction,
        requested_tile_points=requested_tile_points,
        native_complete_integrals=native_complete_integrals,
        native_combined_integrals=native_combined_integrals,
        native_shell_full_range=native_shell_full_range,
        native_integral_resources=native_integral_resources,
        native_integral_host_reserve=native_integral_host_reserve,
        native_integral_device_peak=native_integral_device_peak,
        peak=peak,
        prepared=prepared,
        force_memory=force_memory,
        max_device_bytes=max_device_bytes,
        max_host_bytes=max_host_bytes,
        tensor_work=tensor_work,
        resident_grid_density=resident_grid_density,
        fixed_task_capacity=fixed_task_capacity,
        primitive_tile=primitive_tile,
        max_primitive_records=max_primitive_records,
        task_executions=task_executions,
        host_bound=host_bound,
        use_fitted_integrals=use_fitted_integrals,
    )


def complete_rks_cuda_gradient_diagnostic(
    state: typing.Any,
    basis: typing.Any,
    *,
    compiler: typing.Any,
    cache: typing.Any,
    aot_directory: typing.Any = None,
    native_grid_library: typing.Any = None,
    target: CudaTargetInfo | None = None,
    tile_points: int | None = 256,
    integral_terms: typing.Any = 32,
    primitive_tile: typing.Any = 4096,
    max_device_bytes: typing.Any = 512 << 20,
    max_host_bytes: typing.Any = 256 << 20,
    max_grid_points: typing.Any = 1_000_000,
    max_primitive_records: typing.Any = _DEFAULT_MAX_PRIMITIVE_RECORDS,
    max_grid_pair_visits: typing.Any = 100_000_000,
    max_pending_grid_tiles: typing.Any = 64,
    max_pending_grid_pair_visits: typing.Any = 100_000_000,
    max_ecp_pair_samples: int = 100_000_000,
    prepared: PreparedStationaryCudaExecution | None = None,
    profile_device: bool = False,
    resident_ao_cutoff: float | None = None,
    resident_ao_cache_bytes: int = 16 << 20,
    resident_ao_producer: str = "sampled-jets",
    resident_ao_max_active_fraction: float = 1.0,
    fp32_semilocal_geometry: bool = False,
) -> typing.Any:
    """Execute complete sources, optionally retaining owners for later replay.

    Only an explicit candidate with positive mixed work and a typed numerical
    failure can retry. Drain and discard all sources first, then execute once
    in strict arithmetic at the same authenticated state. Allocation, driver,
    identity failures never authorize a retry. Missing optional mixed transport
    has a separate strict replay, recorded as capability fallback, not numerical
    recovery. Neither replay recursively retries a failed strict execution.
    """
    started = perf_counter()
    kwargs = {
        "compiler": compiler,
        "cache": cache,
        "aot_directory": aot_directory,
        "native_grid_library": native_grid_library,
        "target": target,
        "tile_points": tile_points,
        "integral_terms": integral_terms,
        "primitive_tile": primitive_tile,
        "max_device_bytes": max_device_bytes,
        "max_host_bytes": max_host_bytes,
        "max_grid_points": max_grid_points,
        "max_primitive_records": max_primitive_records,
        "max_grid_pair_visits": max_grid_pair_visits,
        "max_pending_grid_tiles": max_pending_grid_tiles,
        "max_pending_grid_pair_visits": max_pending_grid_pair_visits,
        "max_ecp_pair_samples": max_ecp_pair_samples,
        "prepared": prepared,
        "profile_device": profile_device,
        "resident_ao_cutoff": resident_ao_cutoff,
        "resident_ao_cache_bytes": resident_ao_cache_bytes,
        "resident_ao_producer": resident_ao_producer,
        "resident_ao_max_active_fraction": resident_ao_max_active_fraction,
        "fp32_semilocal_geometry": fp32_semilocal_geometry,
    }
    if prepared is None:
        if not fp32_semilocal_geometry:
            return _complete_rks_cuda_gradient_diagnostic(state, basis, **kwargs)
        with PreparedStationaryCudaExecution() as temporary:
            kwargs["prepared"] = temporary
            return complete_rks_cuda_gradient_diagnostic(state, basis, **kwargs)
    if not isinstance(prepared, PreparedStationaryCudaExecution):
        raise TypeError("prepared CUDA execution has the wrong owner type")
    with prepared._lock:
        if prepared._lease.closed:
            raise RuntimeError("prepared stationary CUDA execution is closed")
        if prepared._lease.running:
            raise RuntimeError("prepared stationary CUDA execution is running")
        try:
            try:
                result = _complete_rks_cuda_gradient_diagnostic(state, basis, **kwargs)
            except _Fp32GeometryUnavailable as error:
                if not fp32_semilocal_geometry:
                    raise
                baseline = prepared._attempt_source_metrics
                attempts = (
                    {}
                    if baseline is None
                    else _metric_delta(prepared.sources.metrics(), baseline)
                )
                prepared._lease.mark_failure()
                prepared._discard_resources()
                kwargs["fp32_semilocal_geometry"] = False
                result = _complete_rks_cuda_gradient_diagnostic(state, basis, **kwargs)
                result = replace(
                    result,
                    work=MappingProxyType(
                        {
                            **result.work,
                            "fp32_semilocal_geometry_requested": True,
                            "fp32_geometry_unavailable": str(error),
                            "rejected_semilocal_work": attempts,
                            "endpoint_seconds": perf_counter() - started,
                        }
                    ),
                )
            except ArithmeticError:
                baseline = prepared._attempt_source_metrics
                if not fp32_semilocal_geometry or baseline is None:
                    raise
                attempts = _metric_delta(prepared.sources.metrics(), baseline)
                if not attempts.get("fp32_geometry_points", 0):
                    raise
                prepared._lease.mark_failure()
                prepared._discard_resources()
                kwargs["fp32_semilocal_geometry"] = False
                result = _complete_rks_cuda_gradient_diagnostic(state, basis, **kwargs)
                result = replace(
                    result,
                    work=MappingProxyType(
                        {
                            **result.work,
                            "fp32_semilocal_geometry_requested": True,
                            "fp64_geometry_retries": 1,
                            "rejected_semilocal_work": attempts,
                            "endpoint_seconds": perf_counter() - started,
                        }
                    ),
                )
        except BaseException:
            prepared._lease.mark_failure()
            if fp32_semilocal_geometry:
                prepared._discard_resources()
            raise
        prepared._lease.mark_success()
        return result
