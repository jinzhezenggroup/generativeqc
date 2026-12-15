"""Executable ProgramIR SPMD lowering, sharding propagation, C++/MPI/NCCL dispatch, and parity simulator.

Builds directly on :mod:`generativeqc_compiler.common.spmd` metadata contracts:

1. :func:`propagate_spmd_sharding`: derives intermediate and output
   :class:`BufferPlacement` records across a multi-call :class:`ProgramIR`
   given input placements and per-call sharding rules (conservatively falling
   back to ``replicated`` on reductions or undeclared calls).
2. :func:`lower_spmd_program`: lowers a validated :class:`SpmdPlan` for a
   specific logical ``rank`` into a concrete, SSA-valid per-rank
   :class:`ProgramIR` with exact local shard buffer sizes/layouts and explicit
   ``spmd.collective.<kind>`` :class:`PlanCall` operations.
3. :func:`emit_spmd_dispatch_cpp`: emits a dependency-free C++17 dispatch
   table translating each lowered ``spmd.collective.*`` call into typed,
   vendor-neutral host-MPI or device-collective dispatch entries.
4. :func:`simulate_spmd_execution`: deterministic multi-rank CPU reference
   simulator verifying exact 1-rank vs 2-rank vs 4-rank numerical parity.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np

from .layout import DenseLayout
from .program import PlanCall, ProgramBuffer, ProgramIR
from .provenance import canonical_hash
from .spmd import (
    BufferPlacement,
    CollectiveSpec,
    DeviceMesh,
    SpmdPlan,
    partition_bounds,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z_0-9]*$")


@dataclass(frozen=True)
class CallShardingRule:
    """Sharding propagation behavior for one ``PlanCall`` in a ``ProgramIR``.

    - ``"preserve"``: if all reads share an identical sharded placement (or a
      single sharded read plus replicated reads) and the written buffer has a
      compatible dense layout, propagate that exact sharding to the output.
    - ``"replicate"``: output is always replicated (e.g. scalar/global reduction).
    - ``"explicit"``: use explicit ``output_placements`` mapping.
    """

    call_name: str
    policy: Literal["preserve", "replicate", "explicit"] = "preserve"
    output_placements: tuple[tuple[str, BufferPlacement], ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.call_name, str) or not self.call_name:
            raise ValueError("CallShardingRule requires a nonempty call_name")
        if self.policy not in ("preserve", "replicate", "explicit"):
            raise ValueError(f"unsupported CallShardingRule policy {self.policy!r}")
        if self.policy == "explicit" and not self.output_placements:
            raise ValueError("explicit sharding policy requires output_placements")


def propagate_spmd_sharding(
    program: ProgramIR,
    mesh: DeviceMesh,
    input_placements: Mapping[str, BufferPlacement],
    *,
    call_rules: Mapping[str, CallShardingRule] | None = None,
) -> tuple[BufferPlacement, ...]:
    """Propagate buffer sharding across a serial ``ProgramIR``."""
    if not isinstance(program, ProgramIR):
        raise TypeError("propagate_spmd_sharding requires ProgramIR")
    if not isinstance(mesh, DeviceMesh):
        raise TypeError("propagate_spmd_sharding requires DeviceMesh")
    rules = dict(call_rules or {})
    buf_by_name = {buf.name: buf for buf in program.buffers}

    placements: dict[str, BufferPlacement] = {}
    for inp in program.inputs:
        if inp in input_placements:
            p = input_placements[inp]
            if p.buffer != inp:
                raise ValueError(f"input placement buffer {p.buffer!r} != {inp!r}")
            placements[inp] = p
        else:
            placements[inp] = BufferPlacement(inp, "replicated")

    for call in program.calls:
        rule = rules.get(call.name, CallShardingRule(call.name, "preserve"))
        if rule.policy == "explicit":
            explicit_map = dict(rule.output_placements)
            for out_name in call.writes:
                placements[out_name] = explicit_map.get(
                    out_name, BufferPlacement(out_name, "replicated")
                )
            continue
        if rule.policy == "replicate":
            for out_name in call.writes:
                placements[out_name] = BufferPlacement(out_name, "replicated")
            continue

        # Conservative "preserve": propagate unique sharding from reads when compatible.
        sharded_reads = [
            placements[r].shard_axes
            for r in call.reads
            if placements[r].kind == "sharded"
        ]
        unique_shardings = set(sharded_reads)
        chosen: tuple[tuple[str, int], ...] = (
            next(iter(unique_shardings)) if len(unique_shardings) == 1 else ()
        )
        for out_name in call.writes:
            buf = buf_by_name[out_name]
            if (
                chosen
                and buf.layout is not None
                and buf.itemsize is not None
                and all(t_ax < len(buf.layout.shape) for _, t_ax in chosen)
            ):
                first_m, first_t = chosen[0]
                placements[out_name] = BufferPlacement(
                    out_name,
                    "sharded",
                    first_m,
                    first_t,
                    extra_shards=chosen[1:],
                )
            else:
                placements[out_name] = BufferPlacement(out_name, "replicated")

    return tuple(placements[buf.name] for buf in program.buffers)


@dataclass(frozen=True)
class LoweredCollectiveOp:
    """One materialized collective ``PlanCall`` in a per-rank lowered ``ProgramIR``."""

    call_name: str
    collective: CollectiveSpec
    input_buffer: str
    output_buffer: str
    local_input_bytes: int
    local_output_bytes: int
    mesh_axis_size: int
    axis_coordinate: int


@dataclass(frozen=True)
class SpmdRankProgram:
    """Executable per-rank SSA ``ProgramIR`` lowered from an :class:`SpmdPlan`."""

    spmd_plan_identity: str
    rank: int
    coordinates: tuple[int, ...]
    program: ProgramIR
    collectives: tuple[LoweredCollectiveOp, ...]
    output_buffer_map: tuple[tuple[str, str], ...]
    identity: str


def lower_spmd_program(plan: SpmdPlan, *, rank: int) -> SpmdRankProgram:
    """Lower an :class:`SpmdPlan` into an executable per-rank SSA :class:`ProgramIR`.

    Each sharded buffer receives its exact per-rank local shape and byte count,
    and each :class:`CollectiveSpec` is materialized immediately after its
    ``after_call`` boundary as an explicit ``PlanCall`` with provider
    ``spmd.collective.<kind>``, rewiring downstream consumers to read the
    synchronized SSA buffer.
    """
    if not isinstance(plan, SpmdPlan):
        raise TypeError("lower_spmd_program requires SpmdPlan")
    coords = plan.mesh.coordinates(rank)
    prog = plan.program

    # Map original buffer name -> current SSA name visible to subsequent calls.
    current_name: dict[str, str] = {buf.name: buf.name for buf in prog.buffers}
    local_buffers: list[ProgramBuffer] = []
    local_buf_by_name: dict[str, ProgramBuffer] = {}

    for buf in prog.buffers:
        l_shape = plan.local_shape(buf.name, rank)
        l_bytes = plan.local_bytes(buf.name, rank)
        if buf.layout is not None and buf.itemsize is not None and l_shape is not None:
            l_layout = DenseLayout(l_shape)
            l_buf = ProgramBuffer(
                buf.name, l_bytes, buf.space, layout=l_layout, itemsize=buf.itemsize
            )
        else:
            l_buf = ProgramBuffer(buf.name, l_bytes, buf.space)
        local_buffers.append(l_buf)
        local_buf_by_name[l_buf.name] = l_buf

    collectives_after: dict[str, list[CollectiveSpec]] = {}
    for coll in plan.collectives:
        collectives_after.setdefault(coll.after_call, []).append(coll)

    lowered_calls: list[PlanCall] = []
    lowered_collectives: list[LoweredCollectiveOp] = []

    for call in prog.calls:
        rewired_reads = tuple(current_name[r] for r in call.reads)
        lowered_calls.append(
            PlanCall(
                name=call.name,
                provider=call.provider,
                identity=f"{call.identity}:rank{rank}",
                reads=rewired_reads,
                writes=call.writes,
            )
        )
        for coll in collectives_after.get(call.name, ()):
            in_buf_name = current_name[coll.buffer]
            in_buf = local_buf_by_name[in_buf_name]
            out_buf_name = f"{coll.buffer}__sync_{coll.name}"
            src_bytes, dst_bytes = plan._collective_local_bytes(coll, rank)
            # If the pre-collective buffer is local partial data feeding an
            # all_gather/reduce_scatter, ensure the collective output buffer
            # carries the exact post-collective shape/bytes.
            if in_buf.layout is not None and in_buf.itemsize is not None:
                target_shape = plan.local_shape(coll.buffer, rank)
                assert target_shape is not None
                out_buf = ProgramBuffer(
                    out_buf_name,
                    dst_bytes,
                    in_buf.space,
                    layout=DenseLayout(target_shape),
                    itemsize=in_buf.itemsize,
                )
            else:
                out_buf = ProgramBuffer(out_buf_name, dst_bytes, in_buf.space)
            local_buffers.append(out_buf)
            local_buf_by_name[out_buf_name] = out_buf

            coll_call_name = f"spmd_{coll.name}"
            lowered_calls.append(
                PlanCall(
                    name=coll_call_name,
                    provider=f"spmd.collective.{coll.kind}",
                    identity=canonical_hash(
                        {
                            "collective": coll.to_payload(),
                            "rank": rank,
                            "mesh": plan.mesh.to_payload(),
                        }
                    ),
                    reads=(in_buf_name,),
                    writes=(out_buf_name,),
                )
            )
            lowered_collectives.append(
                LoweredCollectiveOp(
                    call_name=coll_call_name,
                    collective=coll,
                    input_buffer=in_buf_name,
                    output_buffer=out_buf_name,
                    local_input_bytes=src_bytes,
                    local_output_bytes=dst_bytes,
                    mesh_axis_size=plan.mesh.axis_size(coll.mesh_axis),
                    axis_coordinate=plan.mesh.axis_coordinate(rank, coll.mesh_axis),
                )
            )
            current_name[coll.buffer] = out_buf_name

    out_map = tuple((orig, current_name[orig]) for orig in prog.outputs)
    lowered_outputs = tuple(mapped for _, mapped in out_map)
    rank_prog = ProgramIR(
        name=f"{prog.name}_rank{rank}",
        buffers=tuple(local_buffers),
        inputs=prog.inputs,
        calls=tuple(lowered_calls),
        outputs=lowered_outputs,
    )
    identity = canonical_hash(
        {
            "schema": "generativeqc.common.spmd-rank-program.v1",
            "spmd_plan_identity": plan.identity,
            "rank": rank,
            "program_identity": rank_prog.identity,
        }
    )
    return SpmdRankProgram(
        spmd_plan_identity=plan.identity,
        rank=rank,
        coordinates=coords,
        program=rank_prog,
        collectives=tuple(lowered_collectives),
        output_buffer_map=out_map,
        identity=identity,
    )


_MPI_OP_SYMBOL = {
    "all_reduce": "MPI_Allreduce",
    "reduce_scatter": "MPI_Reduce_scatter",
    "all_gather": "MPI_Allgather",
    "all_to_all": "MPI_Alltoall",
    "halo_exchange": "MPI_Sendrecv",
}

_DEVICE_COLLECTIVE_OP_SYMBOL = {
    "all_reduce": "gqc_device_all_reduce",
    "reduce_scatter": "gqc_device_reduce_scatter",
    "all_gather": "gqc_device_all_gather",
    "all_to_all": "gqc_device_all_to_all",
    "halo_exchange": "gqc_device_halo_exchange",
}


def emit_spmd_dispatch_cpp(
    rank_program: SpmdRankProgram,
    *,
    transport: Literal["mpi", "device_collective"] = "mpi",
    namespace: str = "gqc_spmd",
) -> str:
    """Emit a dependency-free C++17 collective dispatch descriptor header.

    Supports host MPI (``transport="mpi"``) and vendor-neutral GPU collective
    runtime hooks (``transport="device_collective"``) so the common compiler
    layer stays independent of any specific vendor communication library.
    """
    if not isinstance(rank_program, SpmdRankProgram):
        raise TypeError("emit_spmd_dispatch_cpp requires SpmdRankProgram")
    if transport not in ("mpi", "device_collective"):
        raise ValueError(
            f"unsupported SPMD transport {transport!r}; expected 'mpi' or 'device_collective'"
        )
    if not _IDENT_RE.fullmatch(namespace):
        raise ValueError(f"invalid C++ namespace identifier {namespace!r}")

    symbols = _MPI_OP_SYMBOL if transport == "mpi" else _DEVICE_COLLECTIVE_OP_SYMBOL
    lines = [
        "// Generated by generativeqc_compiler.common.spmd_lowering; do not edit.",
        "#pragma once",
        "#include <cstddef>",
        f"namespace {namespace} {{",
        f'inline constexpr char k_spmd_rank_identity[] = "{rank_program.identity}";',
        f'inline constexpr char k_spmd_transport[] = "{transport}";',
        f"inline constexpr std::size_t k_spmd_rank = {rank_program.rank}ULL;",
        f"inline constexpr std::size_t k_spmd_collective_count = {len(rank_program.collectives)}ULL;",
        "struct CollectiveDispatchEntry {",
        "  const char* call_name;",
        "  const char* collective_kind;",
        "  const char* transport_symbol;",
        "  const char* mesh_axis;",
        "  std::size_t participants;",
        "  std::size_t axis_coordinate;",
        "  std::size_t input_bytes;",
        "  std::size_t output_bytes;",
        "};",
    ]
    if rank_program.collectives:
        lines.append(
            f"inline constexpr CollectiveDispatchEntry k_collectives[{len(rank_program.collectives)}] = {{"
        )
        for item in rank_program.collectives:
            c = item.collective
            lines.append(
                f'  {{"{item.call_name}", "{c.kind}", "{symbols[c.kind]}", "{c.mesh_axis}", '
                f"{item.mesh_axis_size}ULL, {item.axis_coordinate}ULL, "
                f"{item.local_input_bytes}ULL, {item.local_output_bytes}ULL}},"
            )
        lines.append("};")
    lines.append(f"}}  // namespace {namespace}")
    return "\n".join(lines) + "\n"


def _slice_global_for_rank(
    array: np.ndarray, placement: BufferPlacement, mesh: DeviceMesh, rank: int
) -> np.ndarray:
    if placement.kind == "replicated":
        return array.copy()
    slices: list[slice] = [slice(None)] * array.ndim
    for mesh_axis, tensor_axis in placement.shard_axes:
        coord = mesh.axis_coordinate(rank, mesh_axis)
        start, stop = partition_bounds(
            array.shape[tensor_axis], mesh.axis_size(mesh_axis), coord
        )
        slices[tensor_axis] = slice(start, stop)
    return array[tuple(slices)].copy()


def _assemble_global_from_ranks(
    per_rank: Sequence[np.ndarray],
    global_shape: tuple[int, ...],
    placement: BufferPlacement,
    mesh: DeviceMesh,
) -> np.ndarray:
    if placement.kind == "replicated":
        return per_rank[0].copy()
    out = np.empty(global_shape, dtype=per_rank[0].dtype)
    for rank, arr in enumerate(per_rank):
        slices: list[slice] = [slice(None)] * len(global_shape)
        for mesh_axis, tensor_axis in placement.shard_axes:
            coord = mesh.axis_coordinate(rank, mesh_axis)
            start, stop = partition_bounds(
                global_shape[tensor_axis], mesh.axis_size(mesh_axis), coord
            )
            slices[tensor_axis] = slice(start, stop)
        out[tuple(slices)] = arr
    return out


def _execute_collective_group(
    coll: CollectiveSpec,
    rank_values: list[np.ndarray],
    mesh: DeviceMesh,
) -> list[np.ndarray]:
    """Execute one collective synchronously across all mesh subgroups along ``coll.mesh_axis``."""
    axis_names = tuple(name for name, _ in mesh.axes)
    ax_idx = axis_names.index(coll.mesh_axis)
    groups: dict[tuple[int, ...], list[tuple[int, int]]] = {}
    for rank in range(mesh.size):
        coords = mesh.coordinates(rank)
        key = (*coords[:ax_idx], *coords[ax_idx + 1 :])
        groups.setdefault(key, []).append((coords[ax_idx], rank))

    results: list[np.ndarray | None] = [None] * mesh.size
    for members in groups.values():
        members.sort(key=lambda item: item[0])
        ordered_ranks = [r for _, r in members]
        ordered_arrs = [rank_values[r] for r in ordered_ranks]
        n = len(ordered_ranks)
        if coll.kind == "all_reduce":
            total = sum(ordered_arrs[1:], ordered_arrs[0].copy())
            for r in ordered_ranks:
                results[r] = total.copy()
        elif coll.kind == "all_gather":
            assert coll.tensor_axis is not None
            gathered = np.concatenate(ordered_arrs, axis=coll.tensor_axis)
            for r in ordered_ranks:
                results[r] = gathered.copy()
        elif coll.kind == "reduce_scatter":
            assert coll.tensor_axis is not None
            total = sum(ordered_arrs[1:], ordered_arrs[0].copy())
            extent = total.shape[coll.tensor_axis]
            for pos, r in enumerate(ordered_ranks):
                start, stop = partition_bounds(extent, n, pos)
                sl = [slice(None)] * total.ndim
                sl[coll.tensor_axis] = slice(start, stop)
                results[r] = total[tuple(sl)].copy()
        elif coll.kind == "all_to_all":
            assert coll.tensor_axis is not None
            t_ax = coll.tensor_axis
            # Split each rank's array into n chunks along t_ax and transpose rank<->chunk.
            splits = [
                [
                    arr[
                        tuple(
                            slice(*partition_bounds(arr.shape[t_ax], n, dst))
                            if ax == t_ax
                            else slice(None)
                            for ax in range(arr.ndim)
                        )
                    ]
                    for dst in range(n)
                ]
                for arr in ordered_arrs
            ]
            for dst, r in enumerate(ordered_ranks):
                results[r] = np.concatenate(
                    [splits[src][dst] for src in range(n)], axis=t_ax
                )
        elif coll.kind == "halo_exchange":
            # Ring neighbor shift along mesh_axis (exchange boundary with (pos + 1) % n).
            for pos, r in enumerate(ordered_ranks):
                results[r] = ordered_arrs[(pos + 1) % n].copy()
        else:
            raise ValueError(f"unsupported collective kind {coll.kind!r}")
    return [arr for arr in results if arr is not None]


def simulate_spmd_execution(
    plan: SpmdPlan,
    global_inputs: Mapping[str, np.ndarray],
    call_executors: Mapping[
        str, Callable[[int, Sequence[np.ndarray]], Sequence[np.ndarray]]
    ],
) -> dict[str, np.ndarray]:
    """Execute a lowered :class:`SpmdPlan` synchronously across all mesh ranks.

    Runs :func:`lower_spmd_program` for every rank ``0 .. mesh.size - 1``,
    dispatches local calls to ``call_executors[call.name](rank, read_arrays)``,
    executes materialized ``spmd.collective.*`` calls across mesh subgroups,
    and reassembles global output arrays for 1-rank vs multi-rank parity testing.
    """
    rank_progs = [lower_spmd_program(plan, rank=r) for r in range(plan.mesh.size)]
    buf_by_name = {buf.name: buf for buf in plan.program.buffers}
    states: list[dict[str, np.ndarray]] = []
    for r in range(plan.mesh.size):
        local_state: dict[str, np.ndarray] = {}
        for inp in plan.program.inputs:
            local_state[inp] = _slice_global_for_rank(
                np.asarray(global_inputs[inp]), plan.placement(inp), plan.mesh, r
            )
        states.append(local_state)

    num_calls = len(rank_progs[0].program.calls)
    coll_by_call = {op.call_name: op.collective for op in rank_progs[0].collectives}
    for step in range(num_calls):
        template_call = rank_progs[0].program.calls[step]
        if template_call.provider.startswith("spmd.collective."):
            coll = coll_by_call[template_call.name]
            in_vals = [
                states[r][rank_progs[r].program.calls[step].reads[0]]
                for r in range(plan.mesh.size)
            ]
            out_vals = _execute_collective_group(coll, in_vals, plan.mesh)
            for r in range(plan.mesh.size):
                out_name = rank_progs[r].program.calls[step].writes[0]
                states[r][out_name] = out_vals[r]
        else:
            fn = call_executors[template_call.name]
            for r in range(plan.mesh.size):
                call_r = rank_progs[r].program.calls[step]
                reads = [states[r][name] for name in call_r.reads]
                writes = fn(r, reads)
                if len(writes) != len(call_r.writes):
                    raise ValueError(
                        f"call {call_r.name!r} returned {len(writes)} outputs, expected {len(call_r.writes)}"
                    )
                for wname, arr in zip(call_r.writes, writes, strict=True):
                    states[r][wname] = np.asarray(arr)

    assembled: dict[str, np.ndarray] = {}
    out_map = dict(rank_progs[0].output_buffer_map)
    for out_name in plan.program.outputs:
        mapped = out_map[out_name]
        placement = plan.placement(out_name)
        buf = buf_by_name[out_name]
        per_rank = [states[r][mapped] for r in range(plan.mesh.size)]
        if placement.kind == "replicated":
            assembled[out_name] = per_rank[0].copy()
        else:
            assert buf.layout is not None
            assembled[out_name] = _assemble_global_from_ranks(
                per_rank, buf.layout.shape, placement, plan.mesh
            )
    _ = math.prod
    return assembled
