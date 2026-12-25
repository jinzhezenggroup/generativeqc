"""Shared multi-stream CUDA DAG scheduler for static (DFT) and dynamic (MLIP) emitters.

Assigns a sequence of kernel/cuBLAS operations to up to ``n_lanes`` CUDA streams
using exact RAW/WAR/WAW hazard detection, vector-clock transitive reduction, and
live-interval CUDA event slot allocation so CUDA Graph capture executes independent
branches as a hardware-parallel DAG.
"""

from __future__ import annotations

import typing
from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True)
class DagOp:
    """One schedulable GPU operation in program order."""

    op_id: int
    writes: tuple[typing.Any, ...]
    reads: tuple[typing.Any, ...]
    uses_cublas: bool = False
    cost: int = 1
    force_lane0: bool = False


@dataclass(frozen=True)
class DagSchedule:
    """Result of multi-stream CUDA DAG scheduling."""

    has_parallel_lanes: bool
    lane_of: dict[int, int]
    waits_before: dict[int, tuple[int, ...]]
    event_slot: dict[int, int]
    step_clock: dict[int, tuple[int, ...]]
    ord_of: dict[int, int]
    max_live_events: int


def _default_hazard(a: DagOp, b: DagOp) -> bool:
    """Return True if two operations conflict on shared logical resource IDs."""
    if a.uses_cublas and b.uses_cublas:
        return True
    ws_a, rs_a = set(a.writes), set(a.reads)
    ws_b, rs_b = set(b.writes), set(b.reads)
    return bool((ws_a & ws_b) or (ws_a & rs_b) or (ws_b & rs_a))


def schedule_cuda_dag_lanes(
    ops: typing.Sequence[DagOp],
    *,
    n_lanes: int = 4,
    n_events: int = 256,
    min_ops: int = 16,
    hazard_fn: typing.Callable[[DagOp, DagOp], bool] | None = None,
) -> DagSchedule:
    """Schedule ``ops`` across up to ``n_lanes`` CUDA streams with exact hazard tracking.

    Events ``0 .. n_lanes - 1`` are reserved for fork/join synchronization at
    graph entry and exit; cross-lane dependency events are allocated from the
    pool ``[n_lanes, n_events)`` using exact live-interval recycling.
    """
    ord_of = {op.op_id: idx for idx, op in enumerate(ops)}
    empty = DagSchedule(
        has_parallel_lanes=False,
        lane_of={op.op_id: 0 for op in ops},
        waits_before={op.op_id: () for op in ops},
        event_slot={},
        step_clock={
            op.op_id: (idx,) + (-1,) * (n_lanes - 1) for idx, op in enumerate(ops)
        },
        ord_of=ord_of,
        max_live_events=0,
    )
    if len(ops) < min_ops or n_lanes < 2:
        return empty

    conflicts = hazard_fn if hazard_fn is not None else _default_hazard
    op_by_id = {op.op_id: op for op in ops}

    lane_of: dict[int, int] = {}
    lane_load = [0] * n_lanes
    step_finish: dict[int, int] = {}
    lane_clock: list[list[int]] = [[-1] * n_lanes for _ in range(n_lanes)]
    step_clock: dict[int, tuple[int, ...]] = {}
    waits_before: dict[int, tuple[int, ...]] = {}
    needs_event: set[int] = set()
    lane_ops: list[list[int]] = [[] for _ in range(n_lanes)]

    for idx, op in enumerate(ops):
        i = op.op_id
        # Find the latest conflicting predecessor on each lane.
        latest_on_lane = [-1] * n_lanes
        for lane in range(n_lanes):
            for j in reversed(lane_ops[lane]):
                if conflicts(op, op_by_id[j]):
                    latest_on_lane[lane] = j
                    break

        if op.uses_cublas or op.force_lane0:
            chosen = 0
        else:
            best_score = None
            chosen = 0
            for lane in range(n_lanes):
                parent_ready = max(
                    (
                        step_finish[j]
                        for src, j in enumerate(latest_on_lane)
                        if j >= 0 and src != lane
                    ),
                    default=0,
                )
                start_t = max(lane_load[lane], parent_ready)
                cross_cnt = sum(
                    1
                    for src, j in enumerate(latest_on_lane)
                    if j >= 0 and src != lane and ord_of[j] > lane_clock[lane][src]
                )
                score = (start_t, cross_cnt, lane_load[lane], lane)
                if best_score is None or score < best_score:
                    best_score = score
                    chosen = lane

        waits: list[int] = []
        clk = lane_clock[chosen]
        for src, j in enumerate(latest_on_lane):
            if j >= 0 and src != chosen and ord_of[j] > clk[src]:
                waits.append(j)
                needs_event.add(j)
                jclk = step_clock[j]
                for k in range(n_lanes):
                    clk[k] = max(clk[k], jclk[k])

        waits_before[i] = tuple(waits)
        lane_of[i] = chosen
        lane_ops[chosen].append(i)
        clk[chosen] = idx
        step_clock[i] = tuple(clk)
        start_t = max(
            [lane_load[chosen], *(step_finish[j] for j in latest_on_lane if j >= 0)]
        )
        lane_load[chosen] = start_t + op.cost
        step_finish[i] = start_t + op.cost

    if len(set(lane_of.values())) <= 1:
        return empty

    # Exact live-interval event-slot allocation: a slot is never reused until its
    # final cross-lane consumer has emitted cudaStreamWaitEvent.
    last_waiter: dict[int, int] = {}
    for idx, op in enumerate(ops):
        for j in waits_before[op.op_id]:
            last_waiter[j] = idx

    free_slots: deque[int] = deque(range(n_lanes, n_events))
    event_slot: dict[int, int] = {}
    max_live_events = 0
    for idx, op in enumerate(ops):
        i = op.op_id
        for j in waits_before[i]:
            if last_waiter[j] == idx:
                free_slots.append(event_slot[j])
        if i in needs_event:
            if not free_slots:
                return empty
            event_slot[i] = free_slots.popleft()
            live = (n_events - n_lanes) - len(free_slots)
            max_live_events = max(max_live_events, live)

    return DagSchedule(
        has_parallel_lanes=True,
        lane_of=lane_of,
        waits_before=waits_before,
        event_slot=event_slot,
        step_clock=step_clock,
        ord_of=ord_of,
        max_live_events=max_live_events,
    )
