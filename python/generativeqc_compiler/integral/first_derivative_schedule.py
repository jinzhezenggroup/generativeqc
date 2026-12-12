"""Bounded s/p/d primitive dispatch using exact center and axis permutations.

Only compiled code is shared. Every ordered consumer weight is still evaluated
once, and derivative center/axis slots are restored before physical scattering.
The existing first-derivative graphs remain the sole mathematical lowering.
"""

import multiprocessing
import os
import typing
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from functools import lru_cache
from itertools import combinations_with_replacement, permutations, product
from pathlib import Path
from time import perf_counter

from generativeqc_compiler.common.cuda_target import CudaTargetInfo
from generativeqc_compiler.common.paths import source_hashes
from generativeqc_compiler.common.semantic_source_cache import cached_sources

from .eri_weights import eri_weight_orbit
from .first_derivative_native import (
    emit_first_derivative_cpu,
    emit_first_derivative_cuda,
)

AXES = tuple(permutations(range(3)))
ERI_CENTERS = eri_weight_orbit((0, 1, 2, 3))
REQUESTS_PER_UNIT = 8
CUDA_REQUESTS_PER_UNIT = 16
MAX_UNIT_BYTES = 4 << 20
MAX_PROGRAM_BYTES = 64 << 20
DerivativeRequest = tuple[str, tuple[str, ...]]
COMPONENT_LABELS = ("", "x", "xx", "xy", "xz", "y", "yy", "yz", "z", "zz")
COMPONENT_OPERATORS = ("overlap", "kinetic", "nuclear_attraction", "four_center_eri")
DISPATCH_ROWS = 3 * len(COMPONENT_LABELS) ** 2 + len(COMPONENT_LABELS) ** 4
DISPATCH_WIDTH = 9
CPU_AOT_COMPONENTS = COMPONENT_LABELS
CPU_AOT_SHARDS = 46
CPU_AOT_SYMBOL_PREFIX = "generativeqc_first_derivative_cpu_shard_"


@dataclass(frozen=True)
class DerivativeBinding:
    request: DerivativeRequest
    # Native center/axis slot -> original center/axis slot.
    centers: tuple[int, ...]
    axes: tuple[int, ...]


@lru_cache(maxsize=16384)
def derivative_binding(operator: str, components: tuple[str, ...]) -> DerivativeBinding:
    """Canonicalize a scalar Cartesian integral, preserving all derivative slots."""
    if operator == "nuclear":
        if components:
            raise ValueError("nuclear derivative has no AO components")
        return DerivativeBinding((operator, ()), (0, 1), (0, 1, 2))
    rank = 4 if operator == "four_center_eri" else 2
    if operator not in ("four_center_eri", "overlap", "kinetic", "nuclear_attraction"):
        raise ValueError("unsupported first derivative operator")
    if len(components) != rank or any(
        not isinstance(c, str)
        or len(c) > 2
        or c != "".join(sorted(c))
        or any(a not in "xyz" for a in c)
        for c in components
    ):
        raise ValueError("first derivative schedule requires s/p/d Cartesian labels")
    centers = ERI_CENTERS if rank == 4 else ((0, 1), (1, 0))
    transformed = {
        c: tuple(
            "".join("xyz"[j] * c.count("xyz"[i]) for j, i in enumerate(axes))
            for axes in AXES
        )
        for c in components
    }
    labels, order, axes = min(
        (tuple(transformed[components[i]][a] for i in order), order, axes)
        for order in centers
        for a, axes in enumerate(AXES)
    )
    if operator == "nuclear_attraction":
        order += (2,)
    return DerivativeBinding((operator, labels), order, axes)


@lru_cache(maxsize=4)
def derivative_requests(
    domain: tuple[str, ...],
) -> tuple[DerivativeRequest, ...]:
    """Finite metadata-only plan; full s/p/d needs 313 ERI representatives."""
    if not domain or len(domain) > 10 or tuple(sorted(set(domain))) != domain:
        raise ValueError(
            "component domain must contain one to ten sorted unique labels"
        )
    requests = {("nuclear", ())}
    # Only the inventory is unordered: runtime bindings still restore every
    # ordered center/axis slot. Pair swaps and electron-pair exchange are exact
    # symmetries already handled by derivative_binding, so enumerate each orbit
    # once before axis canonicalization. Preserve sorted request numbering for
    # the packaged AOT dispatch ABI, including domains not closed under axes.
    pairs = tuple(combinations_with_replacement(domain, 2))
    for operator in ("overlap", "kinetic", "nuclear_attraction"):
        for components in pairs:
            requests.add(derivative_binding(operator, components).request)
    for first, second in combinations_with_replacement(pairs, 2):
        requests.add(derivative_binding("four_center_eri", first + second).request)
    return tuple(sorted(requests))


_EMIT_FIRST_DERIVATIVE_CPU = emit_first_derivative_cpu
_EMIT_FIRST_DERIVATIVE_CUDA = emit_first_derivative_cuda


def _codegen_worker_count(task_count: int) -> int:
    """Return bounded worker count for deterministic parallel shard emission."""
    if task_count <= 1:
        return 1
    override = os.environ.get("GENERATIVEQC_CODEGEN_WORKERS")
    if override is not None:
        try:
            requested = int(override)
        except ValueError:
            requested = 1
        return max(1, min(requested, task_count))
    return max(1, min(os.cpu_count() or 1, 16, task_count))


def _emit_cpu_unit_worker(
    args: tuple[tuple[DerivativeRequest, ...], str | None, bool],
) -> str:
    """Top-level picklable worker for parallel CPU derivative shard emission."""
    selected, symbol, positive_full_moments = args
    if symbol is None:
        return _EMIT_FIRST_DERIVATIVE_CPU(selected)
    return _EMIT_FIRST_DERIVATIVE_CPU(
        selected, symbol=symbol, positive_full_moments=positive_full_moments
    )


def _emit_cuda_unit_worker(
    args: tuple[tuple[DerivativeRequest, ...], str],
) -> str:
    """Top-level picklable worker for parallel CUDA derivative shard emission."""
    selected, symbol = args
    return _EMIT_FIRST_DERIVATIVE_CUDA(selected, symbol=symbol)


def _map_shards_deterministic(
    worker: typing.Callable[[typing.Any], str],
    tasks: list[typing.Any],
    *,
    allow_parallel: bool,
) -> list[str]:
    """Emit shard 0 in-process (warming depfile imports) and rest in parallel."""
    if not tasks:
        return []
    # Running shard 0 in-process guarantees parent sys.modules captures all
    # lazy imports for tools/run_codegen.py Ninja depfile generation.
    first = worker(tasks[0])
    rest = tasks[1:]
    if not rest:
        return [first]
    workers = _codegen_worker_count(len(rest)) if allow_parallel else 1
    if workers <= 1:
        return [first, *(worker(task) for task in rest)]
    try:
        start_method = (
            "forkserver"
            if "forkserver" in multiprocessing.get_all_start_methods()
            else "spawn"
        )
        mp_ctx = multiprocessing.get_context(start_method)
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp_ctx) as pool:
            return [first, *pool.map(worker, rest)]
    except (OSError, PermissionError):
        return [first, *(worker(task) for task in rest)]


@lru_cache(maxsize=4)
def derivative_sources(
    domain: tuple[str, ...],
) -> tuple[tuple[tuple[DerivativeRequest, ...], str], ...]:
    """Bound each translation unit and the whole finite generated source set.

    The small in-process source cache avoids regenerating graphs on warm calls.
    Native artifact consumers must still revalidate source/header/binary and
    toolchain identities through the common compile_runtime cache each time.
    """
    requests = derivative_requests(domain)
    slices = [
        requests[begin : begin + REQUESTS_PER_UNIT]
        for begin in range(0, len(requests), REQUESTS_PER_UNIT)
    ]
    allow_parallel = emit_first_derivative_cpu is _EMIT_FIRST_DERIVATIVE_CPU
    if allow_parallel:
        sources = _map_shards_deterministic(
            _emit_cpu_unit_worker,
            [(selected, None, False) for selected in slices],
            allow_parallel=True,
        )
    else:
        sources = [emit_first_derivative_cpu(selected) for selected in slices]
    units, total = [], 0
    for selected, source in zip(slices, sources, strict=True):
        size = len(source.encode("utf-8"))
        total += size
        if size > MAX_UNIT_BYTES or total > MAX_PROGRAM_BYTES:
            raise ValueError("first derivative generated source budget exceeded")
        units.append((selected, source))
    return tuple(units)


def cpu_aot_symbol(shard: int) -> str:
    if type(shard) is not int or not 0 <= shard < CPU_AOT_SHARDS:
        raise ValueError("CPU derivative AOT shard is out of range")
    return f"{CPU_AOT_SYMBOL_PREFIX}{shard}"


@lru_cache(maxsize=1)
def derivative_cpu_aot_sources() -> tuple[
    tuple[tuple[DerivativeRequest, ...], str], ...
]:
    """Emit the full s/p/d CPU inventory with link-safe exported dispatchers."""

    requests = derivative_requests(CPU_AOT_COMPONENTS)
    slices = [
        (shard, requests[begin : begin + REQUESTS_PER_UNIT])
        for shard, begin in enumerate(range(0, len(requests), REQUESTS_PER_UNIT))
    ]
    allow_parallel = emit_first_derivative_cpu is _EMIT_FIRST_DERIVATIVE_CPU
    if allow_parallel:
        sources = _map_shards_deterministic(
            _emit_cpu_unit_worker,
            [(selected, cpu_aot_symbol(shard), True) for shard, selected in slices],
            allow_parallel=True,
        )
    else:
        sources = [
            emit_first_derivative_cpu(
                selected, symbol=cpu_aot_symbol(shard), positive_full_moments=True
            )
            for shard, selected in slices
        ]
    units, total = [], 0
    for (_, selected), source in zip(slices, sources, strict=True):
        size = len(source.encode("utf-8"))
        total += size
        if size > MAX_UNIT_BYTES or total > MAX_PROGRAM_BYTES:
            raise ValueError("first derivative generated source budget exceeded")
        units.append((selected, source))
    if len(units) != CPU_AOT_SHARDS:
        raise RuntimeError("stationary CPU derivative AOT shard contract drift")
    return tuple(units)


@lru_cache(maxsize=4)
def derivative_cuda_sources(
    domain: tuple[str, ...],
) -> tuple[tuple[tuple[DerivativeRequest, ...], str], ...]:
    """Bound the s/p/d CUDA derivative inventory across relocatable objects."""

    requests = derivative_requests(domain)
    slices = [
        (unit, requests[begin : begin + CUDA_REQUESTS_PER_UNIT])
        for unit, begin in enumerate(range(0, len(requests), CUDA_REQUESTS_PER_UNIT))
    ]
    allow_parallel = emit_first_derivative_cuda is _EMIT_FIRST_DERIVATIVE_CUDA
    if allow_parallel:
        sources = _map_shards_deterministic(
            _emit_cuda_unit_worker,
            [(selected, f"first_derivative_shard_{unit}") for unit, selected in slices],
            allow_parallel=True,
        )
    else:
        sources = [
            emit_first_derivative_cuda(
                selected, symbol=f"first_derivative_shard_{unit}"
            )
            for unit, selected in slices
        ]
    units, total = [], 0
    for (_, selected), source in zip(slices, sources, strict=True):
        size = len(source.encode("utf-8"))
        total += size
        if size > MAX_UNIT_BYTES or total > MAX_PROGRAM_BYTES:
            raise ValueError("first derivative generated CUDA source budget exceeded")
        units.append((selected, source))
    return tuple(units)


@lru_cache(maxsize=4)
def derivative_dispatch_table(domain: tuple[str, ...]) -> tuple[tuple[int, ...], ...]:
    """Immutable runtime dispatch: library, kind, four centers and three axes.

    Slots use base-ten Cartesian label codes, independently of public AO order.
    Unrequested slots remain invalid. This is metadata, never consumer weights.
    """
    requests = {request: i for i, request in enumerate(derivative_requests(domain))}
    table = [(-1,) * DISPATCH_WIDTH] * DISPATCH_ROWS
    for op, operator in enumerate(COMPONENT_OPERATORS):
        rank = 4 if op == 3 else 2
        for labels in product(domain, repeat=rank):
            slot = 0
            for label in labels:
                slot = len(COMPONENT_LABELS) * slot + COMPONENT_LABELS.index(label)
            slot += op * len(COMPONENT_LABELS) ** 2
            binding = derivative_binding(operator, labels)
            kernel = requests[binding.request]
            table[slot] = (
                kernel // REQUESTS_PER_UNIT,
                kernel % REQUESTS_PER_UNIT,
                *binding.centers,
                *([-1] * (4 - len(binding.centers))),
                *binding.axes,
            )
    return tuple(table)


def cached_derivative_cuda_source(
    requests: tuple[DerivativeRequest, ...],
    *,
    cache: Path,
    target: CudaTargetInfo | None = None,
    component_domain: tuple[str, ...] | None = None,
    enabled: bool = True,
) -> tuple[str | tuple[str, ...], dict[str, typing.Any]]:
    """Reuse exact ordered primitive lowering without changing fallback demand.

    Demand projection stays with the qualified runtime capability owner. This
    provider only caches the existing full bounded or nuclear-only recipe and
    returns sources for the unchanged source/header/toolchain binary cache.
    Lowering is target-independent: an optional target is recorded only as
    request provenance. AOT builds can reuse these same sources before their
    architecture-specific compilation without constructing a compiler adapter.
    """
    started = perf_counter()
    if type(enabled) is not bool:
        raise TypeError("stationary source cache selection must be boolean")
    requests = tuple(requests)
    if not requests or len(requests) != len(set(requests)):
        raise ValueError("stationary CUDA requires unique nonempty primitive requests")
    if component_domain is not None and requests != derivative_requests(
        component_domain
    ):
        raise ValueError(
            "stationary CUDA component domain differs from primitive demand"
        )
    recipe = {
        "product": "first-derivative-cuda.v2",
        "dependencies": source_hashes(
            "common",
            "integral",
            assets=(
                "src/integrals/eri_geometry.hpp",
                "src/integrals/range_moments.hpp",
            ),
        ),
        "precision": "FP64/strict/no-fmad",
        "requests": requests,
        "component_domain": component_domain,
        "shard_width": CUDA_REQUESTS_PER_UNIT if component_domain is not None else None,
    }
    recipe_seconds = perf_counter() - started

    def produce() -> tuple[str, ...]:
        if component_domain is not None:
            return tuple(
                source for _, source in derivative_cuda_sources(component_domain)
            )
        return (emit_first_derivative_cuda(requests),)

    sources, work = cached_sources(
        cache if enabled else None,
        recipe,
        produce,
        max_unit_bytes=MAX_UNIT_BYTES
        if component_domain is not None
        else MAX_PROGRAM_BYTES,
        max_total_bytes=MAX_PROGRAM_BYTES,
        expected_units=(len(requests) + CUDA_REQUESTS_PER_UNIT - 1)
        // CUDA_REQUESTS_PER_UNIT
        if component_domain is not None
        else 1,
    )
    work.update(requests=len(requests), recipe_seconds=recipe_seconds)
    if target is not None:
        work["requested_target"] = asdict(target)
    return (sources if component_domain is not None else sources[0]), work
