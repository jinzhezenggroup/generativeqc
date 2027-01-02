"""Dry tile/resource planning, budget validation, and residency resolution for stationary CUDA."""

from __future__ import annotations

import typing
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np
from generative_compiler.common.cuda_adapter import CudaCompilerAdapter
from generative_compiler.common.cuda_target import CudaTargetInfo
from generative_compiler.tensor.cuda_plan import plan_cuda
from generativeqc_compiler.dft.cuda import compile_cuda as compile_grid
from generativeqc_compiler.dft.plan import plan_tiles
from generativeqc_compiler.integral.first_derivative_schedule import (
    COMPONENT_LABELS,
    CUDA_REQUESTS_PER_UNIT,
    cached_derivative_cuda_source,
)
from generativeqc_compiler.method.stationary_cuda import (
    QUALIFIED_SPD_COMPONENTS,
    compile_stationary_cuda,
    load_stationary_aot_artifact,
)
from generativeqc_compiler.method.stationary_resources import (
    plan_stationary_cuda_grid_schedule,
    plan_stationary_cuda_resources,
    stationary_cuda_allocation_bytes,
    stationary_native_pair_reserve,
)

from ._dft_gradient import (
    StationaryDerivativeContract,
    native_ao_geometry_identity,
)
from ._stationary_cuda_policies import (
    _SOURCE_NAMES,
    _component_domain,
    _ExclusiveWallTimeline,
    _resolve_becke_primitive_policy,
    _resolve_phased_becke_policy,
)
from ._stationary_cuda_prepared import (
    PreparedStationaryCudaExecution,
    _native_grid_artifact,
    _stationary_source_cache_enabled,
)

if typing.TYPE_CHECKING:
    from pathlib import Path

    from generativeqc_compiler.method.stationary_gradient import StationaryGradientPlan


@dataclass(frozen=True, slots=True)
class _StationaryCudaTileLayout:
    """One complete dry admission, before artifact lookup or native allocation."""

    grid_plan: typing.Any
    tensor_plans: dict[str, typing.Any]
    host_bound: int
    native_integral_host_reserve: int
    ecp_workspace: int
    ecp_pair_samples: int
    native_geometry_reserve: int
    source_resources: typing.Any
    compact_ecp: bool = False


def _plan_stationary_cuda_tile(
    state: typing.Any,
    basis: typing.Any,
    *,
    plan: typing.Any,
    target: CudaTargetInfo,
    needs_first: bool,
    tile_points: int,
    primitive_tile: int,
    integral_terms: int,
    source_names: tuple[str, ...],
    ecp: bool,
    max_device_bytes: int,
    max_host_bytes: int,
    max_ecp_pair_samples: int,
    reserve_active_ao: bool = True,
    features_only: bool = False,
) -> _StationaryCudaTileLayout:
    """Retain the ordinary force owner inventory for each candidate tile.

    These are capacity queries, not native execution or allocations. In
    particular, a larger AO tile cannot borrow the concurrently live integral
    provider's allowance, hide host staging, or bypass the ECP work guard.
    """
    na, n = basis.natom, basis.nao
    grid_plan = plan_tiles(
        basis,
        backend="cuda",
        order=2 if needs_first else 1,
        tile_points=tile_points,
        # Indexed density preparation owns additional dense packing/validation
        # buffers. A consumer without AO maps must use the dense contract, so
        # unused optional storage cannot exclude an otherwise bounded force.
        active_ao_capacity=n if reserve_active_ao else None,
        features_only=features_only,
        budget_bytes=max_device_bytes,
    )
    # Admit the bounded fallback first. Optional lane expansion uses only the
    # space left after every other retained force owner has been planned.
    minimum_source_bytes = stationary_cuda_allocation_bytes(
        atoms=na,
        aos=n,
        primitives=basis.nprimitive,
        points=tile_points,
        tasks=primitive_tile,
        spins=plan.spin_blocks,
        sources=len(source_names),
        geometry_lanes=min(32, tile_points),
    )
    available = max_device_bytes - grid_plan.peak_bytes - minimum_source_bytes
    if available <= 0:
        raise ValueError("stationary additional-device budget exceeded")
    tensor_plans = {}
    if ecp:
        tensor_plans["reduction"] = plan_cuda(
            plan.reduction_program(atoms=na), target, max_bytes=available
        )
    # Conservative numeric-array bound: compact task pages/sort staging, resident
    # topology mirrors, D/W admission copies, adapter staging, cached Cartesian
    # derivative-kind lookup tables, candidate/publication copies, and tile owners.
    # The component producer reserves 48 additional task-capacity words of
    # transient mixed-radix scratch and seven retained words per public AO even
    # when the scalar fallback is selected. An environment change cannot evade
    # prepared-owner admission. No page-times-Cartesian-fanout storage is retained.
    # Compiler objects, Python headers and the caller's existing SCF snapshot
    # are explicit exclusions, as in the reused grid/TensorIR resource contracts.
    host_bound = (
        grid_plan.host_bytes
        + 8
        * (
            82 * primitive_tile
            + 4 * plan.spin_blocks * n * n
            + 120 * na
            + 12 * (len(source_names) - len(_SOURCE_NAMES)) * na
            + 26 * integral_terms
            + len(COMPONENT_LABELS) ** 4
            + 3 * len(COMPONENT_LABELS) ** 2
            + 3 * tile_points
            + 2 * basis.nprimitive
            + 11 * n
            + 80
        )
        + max((tp.host_bytes for tp in tensor_plans.values()), default=0)
    )
    # The shared Direct provider can use its explicit paired one-electron
    # fallback while these force owners coexist. Charge that host staging as
    # well as reserving its device allowance below; incidental grid-plan slack
    # is not a concurrent-owner resource contract. Retained SCF/snapshot storage
    # remains outside this additional-consumer bound.
    native_integral_host_reserve = (
        stationary_native_pair_reserve(atoms=na, aos=n, primitives=basis.nprimitive)
        if not ecp
        and not bool(getattr(state._source, "density_fitted", False))
        and callable(getattr(state._source, "cuda_integral_derivatives", None))
        else 0
    )
    host_bound += native_integral_host_reserve
    if host_bound > max_host_bytes:
        raise ValueError("stationary additional-host byte budget exceeded")
    ecp_workspace = ecp_pair_samples = 0
    compact_ecp = False
    if ecp:
        from generativeqc_compiler.integral.ecp_policy import (
            COARSE_POLAR_POINTS,
            COARSE_RADIAL_POINTS,
            REFINED_POLAR_POINTS,
            REFINED_RADIAL_POINTS,
        )

        from .resources_hf import _ecp_workspace

        active_pairs = sum(core > 0 for core in state._source.ecp_cores) * (
            n * (n + 1) // 2
        )
        ecp_pair_samples = (
            active_pairs
            * 2
            * (
                COARSE_RADIAL_POINTS * COARSE_POLAR_POINTS**2
                + REFINED_RADIAL_POINTS * REFINED_POLAR_POINTS**2
            )
        )
        if ecp_pair_samples > max_ecp_pair_samples:
            raise ValueError("ECP quadrature pair-sample work budget exceeded")
        # The native checked grids scan every term once per radial/AO pair,
        # including terms that belong to a different ECP center.
        term_count = len(state._source.ecp_terms)
        term_visits = (
            active_pairs * (COARSE_RADIAL_POINTS + REFINED_RADIAL_POINTS) * term_count
        )
        if term_visits > max_ecp_pair_samples:
            raise ValueError("ECP radial term work budget exceeded")
        quote = getattr(state._source, "cuda_ecp_gradient_capacity", None)
        capacity = quote() if callable(quote) else None
        if capacity is not None:
            compact_ecp = True
            ecp_workspace, ecp_host = capacity
            # The provider charge includes its staged result; the caller's
            # compact array and immutable copy are distinct publications.
            host_bound += ecp_host + 96 * na
        else:
            ecp_workspace = _ecp_workspace(
                {
                    "atoms": na,
                    "orbital": {
                        "nbf": n,
                        "cartesian_nbf": n,
                        "primitives": basis.nprimitive,
                        "ecp_terms": term_count,
                    },
                },
                cuda=True,
                library=getattr(state._source, "_library", None),
            )
            for name in ("ecp_local", "ecp_nonlocal"):
                tensor_plans[name] = plan_cuda(
                    plan.integral_block(
                        name, terms=n * n, coordinates=3 * na
                    ).contraction,
                    target,
                    max_bytes=available,
                )
            host_bound += (
                ecp_workspace + 4 * state._source.values.nbytes + 144 * na * n * n
            )
        host_bound += max(t.host_bytes for t in tensor_plans.values())
        if host_bound > max_host_bytes:
            raise ValueError("ECP additional-host byte budget exceeded")
        if ecp_workspace > max_device_bytes:
            raise ValueError("ECP additional-device budget exceeded")
    # Lane expansion is optional: retain the old native provider allowance so
    # a tighter geometry budget cannot disable or OOM an already-admitted
    # prepared integral path. If the old remainder was itself too small, keep
    # all of it and leave that existing provider decision unchanged. The fitted
    # provider has a separate response contract. Only its known snapshot
    # provider can bound the additional one-electron/publication consumer;
    # unknown providers retain their full previously admitted allowance.
    native_geometry_reserve = (
        min(
            max(
                0, available - sum(value.peak_bytes for value in tensor_plans.values())
            ),
            state._source.stationary_integral_device_reserve(
                atoms=na,
                aos=n,
                primitives=basis.nprimitive,
                **({"range_exchange": True} if plan.range_exchange_sources else {}),
            ),
        )
        if not ecp
        and bool(getattr(state._source, "density_fitted", False))
        and callable(getattr(state._source, "stationary_integral_device_reserve", None))
        else max(
            0, available - sum(value.peak_bytes for value in tensor_plans.values())
        )
        if not ecp and bool(getattr(state._source, "density_fitted", False))
        else min(
            max(
                0, available - sum(value.peak_bytes for value in tensor_plans.values())
            ),
            stationary_native_pair_reserve(
                atoms=na, aos=n, primitives=basis.nprimitive
            ),
        )
        if not ecp
        and callable(getattr(state._source, "cuda_integral_derivatives", None))
        else 0
    )
    source_resources = plan_stationary_cuda_resources(
        atoms=na,
        aos=n,
        primitives=basis.nprimitive,
        points=tile_points,
        tasks=primitive_tile,
        spins=plan.spin_blocks,
        sources=len(source_names),
        target=target,
        budget_bytes=max_device_bytes
        - grid_plan.peak_bytes
        - sum(value.peak_bytes for value in tensor_plans.values())
        - native_geometry_reserve,
        phased_becke=_resolve_phased_becke_policy(na, None),
        becke_primitive=bool(_resolve_becke_primitive_policy()),
    )
    return _StationaryCudaTileLayout(
        grid_plan,
        tensor_plans,
        host_bound,
        native_integral_host_reserve,
        ecp_workspace,
        ecp_pair_samples,
        native_geometry_reserve,
        source_resources,
        compact_ecp=compact_ecp,
    )


def _plan_stationary_optional_ao_schedule(
    *,
    grid_points: int,
    tile_points: int | None,
    preferred_tile_points: int,
    requested_maps: bool,
    admit: typing.Callable[[int, bool], tuple[_StationaryCudaTileLayout, typing.Any]],
) -> tuple[_StationaryCudaTileLayout, typing.Any, str | None]:
    """Admit optional indexed storage, retaining the complete dense fallback.

    Both searches are dry and include every concurrent owner's original caps.
    Retrying cannot bypass a grid/work/explicit-tile rejection: dense admission
    rechecks those same constraints. No native allocation or execution is retried.
    """

    def choose(indexed: bool) -> tuple[_StationaryCudaTileLayout, typing.Any]:
        return plan_stationary_cuda_grid_schedule(
            grid_points=grid_points,
            tile_points=tile_points,
            admit=lambda points: admit(points, indexed),
            preferred_tile_points=preferred_tile_points,
        )

    try:
        layout, work = choose(requested_maps)
        return layout, work, None
    except ValueError as error:
        if not requested_maps:
            raise
        indexed_rejection = str(error)
    layout, work = choose(False)
    return layout, work, indexed_rejection


def _stationary_ao_map_reserve(
    cutoff: float | None, requested_bytes: int, host_bound: int, max_host_bytes: int
) -> int:
    """Admit optional mask storage without stealing the dense fallback's budget."""
    if cutoff is not None and (
        type(cutoff) not in (int, float) or not np.isfinite(cutoff) or cutoff <= 0
    ):
        raise ValueError("resident AO cutoff must be finite and positive")
    if type(requested_bytes) is not int or not 0 <= requested_bytes <= 1 << 40:
        raise ValueError("resident AO cache budget must be an integer in [0,2**40]")
    if host_bound > max_host_bytes:
        raise ValueError("stationary additional-host byte budget exceeded")
    return 0 if cutoff is None else min(requested_bytes, max_host_bytes - host_bound)


def _stationary_device_ao_map_reserve(
    layout: _StationaryCudaTileLayout, requested_bytes: int, max_device_bytes: int
) -> int:
    """Keep optional CSR storage out of the native integral provider's reserve.

    Geometry planning already preserves this allowance for the concurrently
    live derivative provider. Spending it on a CSR map afterwards can leave a
    zero provider budget and disable a previously admitted complete force path.
    A declined or smaller map must instead retain the bounded dense fallback.
    """
    dense_device_bound = (
        layout.grid_plan.peak_bytes
        + layout.source_resources.allocation_bytes
        + sum(value.peak_bytes for value in layout.tensor_plans.values())
    )
    available = max_device_bytes - dense_device_bound - layout.native_geometry_reserve
    return min(requested_bytes, max(0, available))


class _ResidentAoMapBinding(typing.Protocol):
    """One optional map allowance retained by any stationary force owner."""

    _resident_ao_maps: typing.Any
    _resident_ao_map_key: tuple[typing.Any, ...] | None


def _stationary_resident_ao_cache(
    prepared: _ResidentAoMapBinding | None,
    grid: typing.Any,
    state: typing.Any,
    resident: typing.Any,
    *,
    cutoff: float | None,
    budget_bytes: int,
    producer: str = "sampled-jets",
    max_active_fraction: float = 1.0,
) -> typing.Any:
    """Bind ordinary or composite force maps to a token-checked resident grid.

    Density-only replay preserves maps. Scientific identity, grid generations,
    derivative layout and omission/resource policy all belong to the binding;
    functional names do not. Disabled selection releases the optional owner.
    """
    if cutoff is None or resident is None:
        if prepared is not None:
            prepared._resident_ao_maps = None
            prepared._resident_ao_map_key = None
        return None
    from ._resident_ao_maps import (
        ResidentAoMapCache,
        ResidentAoMapDomain,
        ResidentDeviceAoMapOwner,
    )

    state._source.check_current()
    domain = ResidentAoMapDomain(
        basis_identity=grid.basis_identity,
        geometry_identity=state.identity.geometry_identity,
        grid_identity=state.identity.grid_identity,
        device=resident.device,
        point_pointer=resident.points,
        point_count=resident.point_count,
        tile_points=grid.plan.tile_points,
        derivative_order=grid.plan.order,
    )
    key = (
        domain,
        id(grid),
        grid.geometry_generation,
        grid.basis_generation,
        float(cutoff),
        budget_bytes,
        producer,
        max_active_fraction,
    )
    owner = None if prepared is None else prepared._resident_ao_maps
    if owner is None or (prepared is not None and prepared._resident_ao_map_key != key):
        # Drop both references before constructing a replacement: its discovery
        # staging must not coexist with the old maps under a one-cache allowance.
        if prepared is not None:
            prepared._resident_ao_maps = None
            prepared._resident_ao_map_key = None
        owner = None
        owner = (
            ResidentDeviceAoMapOwner(
                grid,
                domain,
                cutoff=cutoff,
                budget_bytes=budget_bytes,
                max_active_fraction=max_active_fraction,
                **(
                    {"producer": producer}
                    if producer == "exact-jets-native-bitmask"
                    else {}
                ),
            )
            if producer in {"pre-ao-envelope-native-csr", "exact-jets-native-bitmask"}
            else ResidentAoMapCache(
                grid,
                domain,
                cutoff=cutoff,
                budget_bytes=budget_bytes,
                producer=producer,
            )
        )
        if prepared is not None:
            prepared._resident_ao_maps = owner
            prepared._resident_ao_map_key = key
    owner.reset_work()
    return owner


def _validate_stationary_cuda_compiler_and_budgets(
    state: typing.Any,
    basis: typing.Any,
    *,
    compiler: typing.Any,
    aot_directory: typing.Any,
    native_grid_library: typing.Any,
    target: CudaTargetInfo | None,
    integral_terms: typing.Any,
    primitive_tile: typing.Any,
    max_device_bytes: typing.Any,
    max_host_bytes: typing.Any,
    max_primitive_records: typing.Any,
    max_ecp_pair_samples: int,
    fp32_semilocal_geometry: bool,
    contract_cls: typing.Any = StationaryDerivativeContract,
    geometry_identity_fn: typing.Any = native_ao_geometry_identity,
    compiler_adapter_cls: typing.Any = CudaCompilerAdapter,
) -> tuple[typing.Any, bool, CudaTargetInfo]:
    """Validate snapshot contract, ECP electron count, compiler target, and scalar bounds."""
    if type(fp32_semilocal_geometry) is not bool:
        raise TypeError("FP32 semilocal geometry selection must be boolean")
    contract = contract_cls.for_native_force(state)
    contract.validate(state)
    if state._source.backend != "cuda":
        raise NotImplementedError("CUDA diagnostic requires a native CUDA KS state")
    if state._source.metadata[0] not in (3, 5, 8) or state._source.grid_spec is None:
        raise NotImplementedError(
            "CUDA diagnostic requires supported raw-measure/composition snapshots"
        )
    if (
        basis.identity != state.identity.basis_identity
        or geometry_identity_fn(basis) != state.identity.geometry_identity
    ):
        raise ValueError("stationary CUDA basis/geometry mismatch")
    ecp = state._source.hamiltonian == "scalar-semilocal-ecp"
    # Legacy v3 has no Hamiltonian records. Core-adjusted v3 remains rejected.
    if (
        float(np.sum(state.occupations))
        != sum(a.atomic_number for a in basis.atoms)
        - sum(state._source.ecp_cores)
        - basis.charge
    ):
        raise NotImplementedError("CUDA gradient diagnostic requires bound ECP states")
    if compiler is None:
        if ecp or aot_directory is None or native_grid_library is None:
            raise TypeError(
                "runtime compilation requires an explicit CUDA compiler adapter"
            )
        if not isinstance(target, CudaTargetInfo):
            raise TypeError(
                "packaged stationary CUDA requires an explicit execution target"
            )
    elif not isinstance(compiler, compiler_adapter_cls):
        raise TypeError("an explicit CUDA compiler adapter is required")
    elif target is not None and target != compiler.target:
        raise ValueError("stationary CUDA compiler/execution target mismatch")
    else:
        target = compiler.target
    for value, name, cap in (
        (primitive_tile, "primitive_tile", 4096),
        (integral_terms, "integral_terms", 128),
        (max_device_bytes, "max_device_bytes", 1 << 40),
        (max_host_bytes, "max_host_bytes", 1 << 40),
        (max_primitive_records, "max_primitive_records", 1 << 40),
        (max_ecp_pair_samples, "max_ecp_pair_samples", 1 << 40),
    ):
        if type(value) is not int or not 1 <= value <= cap:
            raise ValueError(f"{name} must be an integer in [1,{cap}]")
    return contract, ecp, target


def _load_unprepared_stationary_artifacts(
    *,
    contract: typing.Any,
    ecp: bool,
    target: CudaTargetInfo,
    requests: typing.Any,
    expansions: typing.Any,
    component_mode: typing.Any,
    functional: int,
    plan: StationaryGradientPlan,
    range_only: bool,
    compiler: typing.Any,
    cache: Path,
    aot_directory: typing.Any,
    native_grid_library: typing.Any,
    spec: typing.Any,
    timeline: _ExclusiveWallTimeline,
    compile_stationary_fn: typing.Any = compile_stationary_cuda,
    load_aot_fn: typing.Any = load_stationary_aot_artifact,
    compile_grid_fn: typing.Any = compile_grid,
    native_grid_artifact_fn: typing.Any = _native_grid_artifact,
) -> tuple[typing.Any, typing.Any, list[typing.Any]]:
    """Compile or load stationary and grid artifacts for an unprepared execution."""
    with timeline.phase("artifact_lookup_compile"):
        artifact = (
            compile_stationary_fn(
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
                include_external=range_only,
            )
            if aot_directory is None or ecp
            else load_aot_fn(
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
            compile_grid_fn(compiler, cache)
            if native_grid_library is None
            else native_grid_artifact_fn(native_grid_library, target.architecture)
        )
    return artifact, grid_artifact, [artifact, grid_artifact]


def _resolve_stationary_native_integrals(
    *,
    state: typing.Any,
    basis: typing.Any,
    ecp: bool,
    na: int,
    n: int,
    range_only: bool,
    prepared: PreparedStationaryCudaExecution | None,
    ao_producer: str,
    ao_map_reserve: int,
    max_device_bytes: int,
    max_host_bytes: int,
    peak: int,
    host_bound: int,
    native_integral_host_reserve: int,
    timeline: _ExclusiveWallTimeline,
    direct_force_reduction: str,
) -> tuple[
    typing.Any,
    typing.Mapping[str, int],
    bool,
    bool,
    int,
    int,
    int,
]:
    """Query prepared native DF/Direct/ECP-complement integral derivatives."""
    native_integral_components = None
    native_integral_resources: typing.Mapping[str, int] = MappingProxyType({})
    fitted_integral_provider = getattr(
        state._source, "density_fitted_integral_derivatives", None
    )
    direct_integral_provider = getattr(state._source, "cuda_integral_derivatives", None)
    use_fitted_integrals = bool(getattr(state._source, "density_fitted", False))
    # Total forces can combine the canonical J/K cotangents before the
    # derivative program. Explicit source exports keep their separate ABI.
    native_combined_integrals = False
    combined_requested = (
        not ecp and not use_fitted_integrals and direct_force_reduction == "combined"
    )
    integral_provider = (
        direct_integral_provider
        if range_only
        else fitted_integral_provider
        if use_fitted_integrals
        else direct_integral_provider
    )
    native_integral_budget = max_device_bytes - peak
    native_integral = None
    if (
        ecp
        and not use_fitted_integrals
        and getattr(state._source, "has_cuda_ecp_integral_complement", False)
        and callable(direct_integral_provider)
    ):
        # Keep optional complement admission inside the original cap. Grid
        # and maps are already admitted independently of this provider.
        if prepared is None and ao_producer in {
            "pre-ao-envelope-native-csr",
            "exact-jets-native-bitmask",
        }:
            native_integral_budget -= ao_map_reserve
        complement_reserve = stationary_native_pair_reserve(
            atoms=na, aos=n, primitives=basis.nprimitive
        )
        retained_host = host_bound if prepared is None else prepared.host_bound
        if (
            complement_reserve <= native_integral_budget
            and retained_host + ao_map_reserve + complement_reserve <= max_host_bytes
        ):
            with timeline.phase("prepared_stationary_integral_derivatives"):
                native_integral = direct_integral_provider(
                    na,
                    native_integral_budget,
                    range_exchange=False,
                    separate_ecp=True,
                )
            if native_integral is not None:
                native_integral_host_reserve = complement_reserve
                host_bound += complement_reserve
    elif not ecp and native_integral_budget > 0 and callable(integral_provider):
        with timeline.phase("prepared_stationary_integral_derivatives"):
            native_integral = (
                integral_provider(na, native_integral_budget)
                if use_fitted_integrals and not range_only
                else integral_provider(
                    na,
                    native_integral_budget,
                    range_exchange=range_only,
                    **({"combined_two_electron": True} if combined_requested else {}),
                )
            )
            if combined_requested and native_integral is None:
                # An older native library may expose only v1. Preserve its
                # complete bounded owner before considering an AO fallback;
                # errors or malformed combined outputs still fail closed.
                native_integral = integral_provider(
                    na, native_integral_budget, range_exchange=False
                )
                combined_requested = False
    if native_integral is not None:
        native_integral_components, native_integral_resources = native_integral
        native_integral_components = np.asarray(native_integral_components)
        if (
            native_integral_components.shape
            != (3 if combined_requested else 5 if range_only else 4, na, 3)
            or not np.isfinite(native_integral_components).all()
        ):
            raise RuntimeError(
                "prepared stationary integral source returned invalid output"
            )
        native_combined_integrals = combined_requested
    if (use_fitted_integrals or range_only) and native_integral_components is None:
        raise NotImplementedError(
            "density-fitted stationary derivative provider is unavailable; "
            "Direct derivative fallback would change the Hamiltonian"
        )
    return (
        native_integral_components,
        native_integral_resources,
        use_fitted_integrals,
        native_combined_integrals,
        native_integral_budget,
        native_integral_host_reserve,
        host_bound,
    )


def _resolve_stationary_grid_residency(
    *,
    state: typing.Any,
    basis: typing.Any,
    spec: typing.Any,
    device: int,
    profile_device: bool,
) -> tuple[typing.Any, int, dict[str, typing.Any]]:
    """Validate optional resident molecular-grid lease and report H2D accounting."""
    grid_points = len(state.grid.points)
    resident_grid_provider = getattr(state._source, "cuda_resident_grid", None)
    resident_grid = (
        resident_grid_provider() if callable(resident_grid_provider) else None
    )
    if resident_grid is not None:
        if resident_grid.device != device or resident_grid.point_count != grid_points:
            raise ValueError(
                "resident molecular-grid lease differs from stationary state"
            )
        points_per_atom = 0 if spec.version == 4 else spec.points_per_atom
        if grid_points != spec.point_count(a.atomic_number for a in basis.atoms):
            raise ValueError(
                "resident molecular grid is not the expected atom-major GridSpec"
            )
        if profile_device:
            grid_residency = {
                "grid_owner_source": "profile-host-materialized-atom-major-index",
                "grid_owner_h2d_bytes": grid_points * 8,
                "grid_point_source": "exact-native-resident-grid",
                "grid_point_h2d_bytes": 0,
                "grid_weight_source": "profile-host-snapshot",
                "grid_weight_h2d_bytes": grid_points * 8,
                "grid_atomic_measure_source": "profile-host-snapshot",
                "grid_atomic_measure_h2d_bytes": grid_points * 8,
            }
        else:
            grid_residency = {
                "grid_owner_source": "implicit-atom-major-index",
                "grid_owner_h2d_bytes": 0,
                "grid_point_source": "exact-native-resident-grid",
                "grid_point_h2d_bytes": 0,
                "grid_weight_source": "exact-native-resident-grid",
                "grid_weight_h2d_bytes": 0,
                "grid_atomic_measure_source": "exact-native-resident-grid",
                "grid_atomic_measure_h2d_bytes": 0,
            }
    else:
        points_per_atom = 0
        grid_residency = {
            "grid_owner_source": "host-grid-owners",
            "grid_owner_h2d_bytes": grid_points * 8,
            "grid_point_source": "host-grid-points",
            "grid_point_h2d_bytes": 3 * grid_points * 8,
            "grid_weight_source": "host-grid-weights",
            "grid_weight_h2d_bytes": grid_points * 8,
            "grid_atomic_measure_source": "host-grid-atomic-measures",
            "grid_atomic_measure_h2d_bytes": grid_points * 8,
        }
    return resident_grid, points_per_atom, grid_residency
