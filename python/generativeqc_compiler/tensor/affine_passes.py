"""Composable middle-end optimization and scheduling passes for affine TensorIR.

This module unifies the seven recurring optimization patterns for runtime-sized
FP64 affine TensorIR programs (shared by both CUDA and CPU host emitters) into
one deterministic, inspectable PassManager pipeline:

1. ``cse_and_canonicalize``: exact value-numbering CSE preserving AD primal
   ``program.definitions`` and FP64 summation order.
2. ``order_and_validate``: affine domain/dtype admission and priority-root
   topological ordering.
3. ``batch_invariance``: multi-RHS invariance partitioning into shared versus
   lane-varying subgraphs.
4. ``tile_and_reduction_plan``: shared-memory 2D matrix product tiling and
   block-cooperative 1D reduction selection under explicit shared-memory budgets.
5. ``fusion_plan``: single-consumer elementwise and contraction-epilogue fusion
   with exact materialized boundary discovery (composing cleanly with tiling,
   multi-RHS batching, and arena reuse).
6. ``register_and_tile_split_plan``: target-budget-driven accumulator-group
   splitting for interleaved fused epilogues and shared-memory AO adjoint tile
   launch partitioning.
7. ``arena_reuse_plan``: liveness-based (``common.storage.analyze_lifetimes``)
   arena slot assignment with optional cross-size symbolic coalescing,
   race-free in-place ``add`` donation, and disjoint shared/per-lane multi-RHS
   arena partitions.

No backend code emission, GPU probing, or method-specific policy belongs here.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from fractions import Fraction
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from generativeqc_compiler.common.cuda_cost_model import static_cuda_cost
from generativeqc_compiler.common.cuda_target import CudaTargetInfo, cuda_target_info
from generativeqc_compiler.common.gpu_profitability import GpuProfitability
from generativeqc_compiler.common.pass_manager import PassManager, PassRecord, PassStage
from generativeqc_compiler.common.provenance import canonical_hash
from generativeqc_compiler.common.storage import (
    BufferOp,
    BufferValue,
    MemoryEffect,
    analyze_lifetimes,
)

from .optimize import rewrite
from .program import Program, _topological

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from .ir import Node

AFFINE_PRIMITIVES = frozenset(
    (
        "input",
        "constant",
        "add",
        "multiply",
        "einsum",
        "reduce",
        "transpose",
        "broadcast",
    )
)

AFFINE_SCHEDULE_PASSES = (
    "cse_and_canonicalize",
    "order_and_validate",
    "batch_invariance",
    "tile_and_reduction_plan",
    "fusion_plan",
    "register_and_tile_split_plan",
    "arena_reuse_plan",
)


def _positive_int(value: Any, label: str) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"{label} must be a positive integer")
    return value


def _bool_flag(value: Any, label: str) -> bool:
    if type(value) is not bool:
        raise TypeError(f"{label} must be a boolean")
    return value


@dataclass(frozen=True)
class AffineTargetConfig:
    """Hardware and resource budget limits for affine tiling and splitting passes.

    Default limits match the established FP64 CUDA targets (16x16 shared-memory
    matrix tiles, 32x16x2x2 AO adjoint tiles, 48 KiB static shared memory,
    64 registers per thread, and at most 8 live FP64 accumulators per loop or
    tile group). Lowering any budget deterministically tightens tile admission
    and splits register-heavy loops or tile groups without changing mathematics.
    """

    matrix_tile: int = 16
    ao_tile_rows: int = 32
    ao_tile_inner: int = 16
    ao_tile_points: int = 2
    ao_tile_rights: int = 2
    max_shared_bytes: int = 48 * 1024
    max_accumulators_per_loop: int = 8
    max_accumulators_per_tile_group: int = 8
    registers_per_accumulator: int = 4
    base_registers_per_thread: int = 24
    max_registers_per_thread: int = 64
    cooperative_threads: int = 128
    cuda_arch: str | None = None
    cuda_target: CudaTargetInfo | None = None

    def __post_init__(self) -> None:
        for name in (
            "matrix_tile",
            "ao_tile_rows",
            "ao_tile_inner",
            "ao_tile_points",
            "ao_tile_rights",
            "max_shared_bytes",
            "max_accumulators_per_loop",
            "max_accumulators_per_tile_group",
            "registers_per_accumulator",
            "base_registers_per_thread",
            "max_registers_per_thread",
            "cooperative_threads",
        ):
            _positive_int(getattr(self, name), name)
        if self.cooperative_threads & (self.cooperative_threads - 1):
            raise ValueError("cooperative_threads must be a power of two")
        if self.max_registers_per_thread <= self.base_registers_per_thread:
            raise ValueError(
                "max_registers_per_thread must exceed base_registers_per_thread"
            )
        if self.cuda_target is not None and not isinstance(
            self.cuda_target, CudaTargetInfo
        ):
            raise TypeError("cuda_target must be a CudaTargetInfo instance or None")
        if self.cuda_arch is not None:
            # Validate target architecture eagerly through the shared table.
            cuda_target_info(self.cuda_arch)

    @classmethod
    def for_cuda_target(
        cls, target: str | CudaTargetInfo, **overrides: Any
    ) -> AffineTargetConfig:
        """Build a target-calibrated affine config from shared CudaTargetInfo limits."""
        if isinstance(target, CudaTargetInfo):
            explicit_target: CudaTargetInfo | None = target
            info = target
        else:
            explicit_target = None
            info = cuda_target_info(target)
        defaults: dict[str, Any] = {
            "max_shared_bytes": min(48 * 1024, info.shared_memory_per_block_optin),
            "max_registers_per_thread": min(64, info.maximum_registers_per_thread),
            "cuda_arch": info.architecture,
            # Retain caller-supplied CudaTargetInfo limits rather than resetting
            # custom register/SMEM bounds to catalog defaults.
            "cuda_target": explicit_target,
        }
        defaults.update(overrides)
        return cls(**defaults)

    @property
    def epilogue_threads(self) -> int:
        """Actual launch block size for non-cooperative add-root epilogue kernels."""
        return 128

    @property
    def matrix_tile_shared_bytes(self) -> int:
        """Static shared-memory bytes for one bank-conflict-padded 2D matrix tile pair."""
        return 2 * self.matrix_tile * (self.matrix_tile + 1) * 8

    @property
    def ao_tile_threads(self) -> int:
        """Thread block size for one point/AO shared-memory adjoint tile."""
        return self.ao_tile_rows * self.ao_tile_points * self.ao_tile_rights

    @property
    def ao_tile_matrix_words(self) -> int:
        """FP64 words per bank-conflict-padded AO density tile."""
        return self.ao_tile_inner * (self.ao_tile_rows + 1)

    @property
    def ao_tile_panel_words(self) -> int:
        """FP64 words per shared-memory AO/weight panel tile."""
        return self.ao_tile_inner * self.ao_tile_points

    def ao_tile_shared_words(self, matrices: int, panels: int) -> int:
        """Total FP64 shared-memory words for one AO adjoint tile kernel."""
        return matrices * self.ao_tile_matrix_words + panels * self.ao_tile_panel_words

    @property
    def register_budget_accumulators(self) -> int:
        """Maximum concurrent FP64 accumulators admitted by the register budget."""
        available = self.max_registers_per_thread - self.base_registers_per_thread
        return max(1, available // self.registers_per_accumulator)

    @property
    def effective_accumulator_limit(self) -> int:
        """Upper bound on live accumulators in one interleaved epilogue loop."""
        return min(self.max_accumulators_per_loop, self.register_budget_accumulators)

    @property
    def effective_tile_group_accumulator_limit(self) -> int:
        """Upper bound on accumulators per AO tile register-pressure bucket."""
        return min(
            self.max_accumulators_per_tile_group, self.effective_accumulator_limit
        )

    def to_payload(self) -> dict[str, Any]:
        """Serialize target configuration for deterministic provenance hashing."""
        payload: dict[str, Any] = {
            "matrix_tile": self.matrix_tile,
            "ao_tile_rows": self.ao_tile_rows,
            "ao_tile_inner": self.ao_tile_inner,
            "ao_tile_points": self.ao_tile_points,
            "ao_tile_rights": self.ao_tile_rights,
            "max_shared_bytes": self.max_shared_bytes,
            "max_accumulators_per_loop": self.max_accumulators_per_loop,
            "max_accumulators_per_tile_group": self.max_accumulators_per_tile_group,
            "registers_per_accumulator": self.registers_per_accumulator,
            "base_registers_per_thread": self.base_registers_per_thread,
            "max_registers_per_thread": self.max_registers_per_thread,
            "cooperative_threads": self.cooperative_threads,
        }
        if self.cuda_arch is not None:
            payload["cuda_arch"] = self.cuda_arch
        if self.cuda_target is not None:
            payload["cuda_target_limits"] = self.cuda_target.to_payload()
        return payload


@dataclass(frozen=True)
class AffineSchedulePolicy:
    """Declarative, composable middle-end optimization policy for affine lowering.

    Every optimization pass composes cleanly with every other pass:
    - CSE runs before ordering/fusion/tiling/arena planning while preserving
      AD primal ``program.definitions``.
    - Shared-memory matrix tiling and cooperative reductions partition disjoint
      contraction sets; fusion respects both without artificial rejections.
    - Liveness/cross-size arena reuse and race-free in-place ``add`` donation
      operate over the post-fusion materialized DAG, with disjoint shared and
      per-lane partitions whenever multi-RHS batching is active.
    - Register-budget splitting bounds accumulator pressure in both interleaved
      epilogue loops and shared-memory AO adjoint tile groups.
    """

    cse: bool = False
    fuse_elementwise: bool = False
    fuse_contraction_epilogues: bool = False
    fuse_io: bool = False
    parallel_scalar_reduction: bool = False
    parallel_output_reduction: bool = False
    tiled_matrix_products: bool = False
    tiled_ao_adjoints: bool = False
    reuse_intermediate_storage: bool = False
    cross_size_arena_reuse: bool = False
    inplace_add: bool = False
    interleave_epilogue_reductions: bool = False
    target: AffineTargetConfig = field(default_factory=AffineTargetConfig)

    def __post_init__(self) -> None:
        for name in (
            "cse",
            "fuse_elementwise",
            "fuse_contraction_epilogues",
            "fuse_io",
            "parallel_scalar_reduction",
            "parallel_output_reduction",
            "tiled_matrix_products",
            "tiled_ao_adjoints",
            "reuse_intermediate_storage",
            "cross_size_arena_reuse",
            "inplace_add",
            "interleave_epilogue_reductions",
        ):
            _bool_flag(getattr(self, name), name)
        if not isinstance(self.target, AffineTargetConfig):
            raise TypeError("schedule target must be an AffineTargetConfig")
        if self.inplace_add and not self.reuse_intermediate_storage:
            raise ValueError("in-place adds require intermediate storage reuse")
        if self.cross_size_arena_reuse and not self.reuse_intermediate_storage:
            raise ValueError(
                "cross-size arena reuse requires intermediate storage reuse"
            )

    def to_payload(self) -> dict[str, Any]:
        """Serialize policy for deterministic schedule identity hashing."""
        return {
            "cse": self.cse,
            "fuse_elementwise": self.fuse_elementwise,
            "fuse_contraction_epilogues": self.fuse_contraction_epilogues,
            "fuse_io": self.fuse_io,
            "parallel_scalar_reduction": self.parallel_scalar_reduction,
            "parallel_output_reduction": self.parallel_output_reduction,
            "tiled_matrix_products": self.tiled_matrix_products,
            "tiled_ao_adjoints": self.tiled_ao_adjoints,
            "reuse_intermediate_storage": self.reuse_intermediate_storage,
            "cross_size_arena_reuse": self.cross_size_arena_reuse,
            "inplace_add": self.inplace_add,
            "interleave_epilogue_reductions": self.interleave_epilogue_reductions,
            "target": self.target.to_payload(),
        }


AFFINE_BASELINE_POLICY = AffineSchedulePolicy()
"""Conservative materializing baseline (legacy default when no flags are set)."""

AFFINE_STANDARD_CUDA_POLICY = AffineSchedulePolicy(
    cse=True,
    fuse_elementwise=True,
    fuse_contraction_epilogues=True,
    fuse_io=True,
    tiled_matrix_products=True,
    reuse_intermediate_storage=True,
    cross_size_arena_reuse=True,
    inplace_add=True,
    interleave_epilogue_reductions=True,
)
"""Unified production CUDA affine schedule composing all generic middle-end passes."""

AFFINE_STANDARD_HOST_POLICY = AffineSchedulePolicy(
    cse=True,
    fuse_elementwise=True,
    reuse_intermediate_storage=True,
    cross_size_arena_reuse=True,
    inplace_add=True,
)
"""Unified production CPU host affine schedule (preserves binary contraction SIMD)."""


def affine_product(values: Sequence[str]) -> str:
    """Return a multiplicative C++ extent expression, or ``1`` when empty."""
    return " * ".join(values) or "1"


def affine_address(coordinates: Sequence[str], dimensions: Sequence[str]) -> str:
    """Emit a row-major flat offset expression without leading zero terms."""
    if not coordinates:
        return "0"
    expression = coordinates[0]
    for coordinate, extent in zip(coordinates[1:], dimensions[1:], strict=True):
        expression = f"({expression} * {extent} + {coordinate})"
    return expression


def format_scaled_term(coord: str, stride: str) -> str:
    """Format ``coord * stride`` cleanly, omitting unit strides."""
    if stride == "1":
        return coord
    if " " in stride:
        return f"{coord} * ({stride})"
    return f"{coord} * {stride}"


def sum_weighted_terms(terms: Sequence[tuple[str, str]]) -> str:
    """Format a sum of ``(coord, stride)`` products, or ``0`` if empty."""
    if not terms:
        return "0"
    return " + ".join(format_scaled_term(coord, stride) for coord, stride in terms)


def decompose_linear_offset(
    coord_exprs: Sequence[str],
    dim_exprs: Sequence[str],
    var: str,
) -> tuple[tuple[tuple[str, str], ...], tuple[str, ...]]:
    """Split a flat tensor offset into invariant base terms and ``var`` strides."""
    base_terms: list[tuple[str, str]] = []
    var_strides: list[str] = []
    for axis, coord in enumerate(coord_exprs):
        stride = affine_product(dim_exprs[axis + 1 :])
        if coord == var:
            var_strides.append(stride)
        else:
            base_terms.append((coord, stride))
    return tuple(base_terms), tuple(var_strides)


def matrix_axes(node: Node) -> tuple[tuple[int, ...], ...] | None:
    """Flatten a two-panel contraction into (batch, row, column, inner) label groups."""
    if node.op != "einsum":
        return None
    operands = [axes for axes in node.attrs["labels"] if axes]
    if len(operands) != 2 or any(len(set(axes)) != len(axes) for axes in operands):
        return None
    lhs, rhs = map(set, operands)
    output = node.attrs["output"]
    free = set(output)
    if (lhs ^ rhs) - free:
        return None  # One-sided reductions are not matrix products.
    axes = (
        tuple(axis for axis in output if axis in lhs & rhs),
        tuple(axis for axis in output if axis in lhs - rhs),
        tuple(axis for axis in output if axis in rhs - lhs),
        tuple(sorted((lhs & rhs) - free)),
    )
    return axes if all(axes[1:]) else None


def matrix_extents(
    node: Node, axes: tuple[tuple[int, ...], ...], extents: Mapping[str, str]
) -> tuple[str, ...]:
    """Return runtime extent expressions for (batch, row, column, inner) axis groups."""
    dimensions = {
        label: f"shape.{extents[index.space.name]}"
        for operand, labels in zip(node.inputs, node.attrs["labels"], strict=True)
        for label, index in zip(labels, operand.spec.indices, strict=True)
    }
    return tuple(
        " * ".join(dimensions[label] for label in group) or "1" for group in axes
    )


def _node_dims(
    node: Node,
    extents: Mapping[str, str],
    *,
    backend_label: str,
) -> tuple[str, ...]:
    result: list[str] = []
    for axis in node.spec.indices:
        if axis.start or axis.stop != axis.space.size or axis.selection is not None:
            raise ValueError(f"{backend_label} requires full-range unselected axes")
        if axis.space.name not in extents:
            raise ValueError(f"unbound runtime index space: {axis.space.name}")
        result.append(f"shape.{extents[axis.space.name]}")
    return tuple(result)


@dataclass(frozen=True)
class MatrixTileSpec:
    """Shared-memory 2D tiled matrix contraction decision for one einsum node."""

    axes: tuple[tuple[int, ...], ...]
    tile: int
    shared_bytes: int


@dataclass(frozen=True)
class CooperativeReductionSpec:
    """Block-cooperative 1D tree reduction decision for one einsum/reduce node."""

    labels: tuple[tuple[int, ...], ...]
    output_labels: tuple[int, ...]
    dimensions_by_label: Mapping[int, str]
    reduced_label: int
    threads: int


@dataclass(frozen=True)
class EpilogueSplitSpec:
    """Register-budget accumulator splitting decision for one fused elementwise kernel."""

    accumulator_limit: int
    total_interleaved_sums: int
    chunk_counts_by_extent: Mapping[str, tuple[int, ...]]
    estimated_peak_registers: int
    occupancy_upper_bound: float | None = None
    limiting_resources: tuple[str, ...] = ()


@dataclass(frozen=True)
class AoAdjointTileSpec:
    """Shared-memory panel/matrix reuse specification for one point/AO output."""

    output_node: Node
    sum_count: int
    matrix_tiles: int
    panel_tiles: int
    shared_words: int
    shared_bytes: int
    register_bucket: int


@dataclass(frozen=True)
class AoAdjointTileGroup:
    """One shared-memory + register-pressure compatible launch group of AO tiles."""

    group_id: int
    register_bucket: int
    members: tuple[Node, ...]
    max_shared_words: int
    max_shared_bytes: int
    occupancy_upper_bound: float | None = None
    limiting_resources: tuple[str, ...] = ()


@dataclass(frozen=True)
class AffineArenaSlot:
    """One symbolic arena slot in either the shared or per-lane partition."""

    partition: str  # "shared" or "varying"
    slot_id: int
    member_indices: tuple[int, ...]
    representative_indices: tuple[int, ...]
    symbolic_shapes: tuple[tuple[str, ...], ...]


@dataclass(frozen=True)
class AffineArenaPlan:
    """Partitioned liveness-based arena allocation plan over materialized nodes."""

    shared_slots: tuple[AffineArenaSlot, ...]
    varying_slots: tuple[AffineArenaSlot, ...]
    node_slot: Mapping[Node, tuple[str, int]]
    inplace_donors: Mapping[Node, Node]
    slots_before_reuse: int
    slots_after_reuse: int
    cross_size_merges: int


@dataclass(frozen=True)
class AffineProgramSchedule:
    """Complete deterministic middle-end schedule for one affine TensorIR program."""

    name: str
    backend: str
    original_logical_hash: str
    program: Program
    policy: AffineSchedulePolicy
    extents: Mapping[str, str]
    nodes: tuple[Node, ...]
    positions: Mapping[Node, int]
    inputs: tuple[Node, ...]
    outputs: frozenset[Node]
    node_dims: Mapping[Node, tuple[str, ...]]
    symmetric_outputs: frozenset[str]
    authenticated_inputs: frozenset[str]
    right_inputs: frozenset[str]
    batched: bool
    varying: frozenset[Node]
    needed_for_varying: frozenset[Node]
    matrix_tiles: Mapping[Node, MatrixTileSpec]
    cooperative_reductions: Mapping[Node, CooperativeReductionSpec]
    absorbed: frozenset[Node]
    kernel_inputs: Mapping[Node, tuple[Node, ...]]
    materialized_nodes: tuple[Node, ...]
    epilogue_splits: Mapping[Node, EpilogueSplitSpec]
    ao_tiles: Mapping[Node, AoAdjointTileSpec]
    ao_tile_groups: tuple[AoAdjointTileGroup, ...]
    arena: AffineArenaPlan
    cse_nodes_removed: int
    pass_pipeline_identity: str
    pass_records: tuple[PassRecord, ...]

    @property
    def identity(self) -> str:
        """Deterministic SHA-256 identity of this schedule and its decisions."""
        return canonical_hash(self.summary())

    def summary(self) -> dict[str, Any]:
        """Return compact inspectable diagnostics for every middle-end pass."""
        total_epilogue_chunks = sum(
            len(chunks)
            for spec in self.epilogue_splits.values()
            for chunks in spec.chunk_counts_by_extent.values()
        )
        return {
            "schema": "generativeqc.tensor.affine-schedule.v1",
            "name": self.name,
            "backend": self.backend,
            "original_logical_hash": self.original_logical_hash,
            "scheduled_logical_hash": self.program.logical_hash,
            "policy": self.policy.to_payload(),
            "pipeline_identity": self.pass_pipeline_identity,
            "nodes_before_cse": len(self.nodes) + self.cse_nodes_removed,
            "nodes_after_cse": len(self.nodes),
            "cse_nodes_removed": self.cse_nodes_removed,
            "materialized_kernels": len(self.materialized_nodes),
            "absorbed_nodes": len(self.absorbed),
            "batched": self.batched,
            "shared_nodes": len(self.nodes) - len(self.varying),
            "varying_nodes": len(self.varying),
            "matrix_tiled_nodes": len(self.matrix_tiles),
            "cooperative_reduction_nodes": len(self.cooperative_reductions),
            "ao_tiled_outputs": len(self.ao_tiles),
            "ao_tile_groups": len(self.ao_tile_groups),
            "epilogue_split_kernels": len(self.epilogue_splits),
            "epilogue_loop_chunks": total_epilogue_chunks,
            "arena_slots_before": self.arena.slots_before_reuse,
            "arena_slots_after": self.arena.slots_after_reuse,
            "shared_arena_slots": len(self.arena.shared_slots),
            "varying_arena_slots": len(self.arena.varying_slots),
            "cross_size_merges": self.arena.cross_size_merges,
            "inplace_add_count": len(self.arena.inplace_donors),
            "passes": [
                {
                    "name": record.name,
                    "version": record.version,
                    "changed": record.changed,
                    "invalidated_analyses": list(record.invalidated_analyses),
                }
                for record in self.pass_records
            ],
        }


@dataclass(frozen=True)
class _ScheduleBuildState:
    """Immutable carrier threaded through the affine PassManager stages."""

    name: str
    backend: str
    original_program: Program
    program: Program
    policy: AffineSchedulePolicy
    extents: Mapping[str, str]
    first_outputs: tuple[str, ...]
    symmetric_outputs: frozenset[str]
    authenticated_inputs: frozenset[str]
    right_inputs: frozenset[str]
    strict_ao_tiles: bool
    allow_symmetries: bool
    cse_nodes_removed: int = 0
    nodes: tuple[Node, ...] = ()
    positions: Mapping[Node, int] = field(default_factory=lambda: MappingProxyType({}))
    inputs: tuple[Node, ...] = ()
    outputs: frozenset[Node] = frozenset()
    node_dims: Mapping[Node, tuple[str, ...]] = field(
        default_factory=lambda: MappingProxyType({})
    )
    batched: bool = False
    varying: frozenset[Node] = frozenset()
    needed_for_varying: frozenset[Node] = frozenset()
    matrix_tiles: Mapping[Node, MatrixTileSpec] = field(
        default_factory=lambda: MappingProxyType({})
    )
    cooperative_reductions: Mapping[Node, CooperativeReductionSpec] = field(
        default_factory=lambda: MappingProxyType({})
    )
    absorbed: frozenset[Node] = frozenset()
    kernel_inputs: Mapping[Node, tuple[Node, ...]] = field(
        default_factory=lambda: MappingProxyType({})
    )
    materialized_nodes: tuple[Node, ...] = ()
    epilogue_splits: Mapping[Node, EpilogueSplitSpec] = field(
        default_factory=lambda: MappingProxyType({})
    )
    ao_tiles: Mapping[Node, AoAdjointTileSpec] = field(
        default_factory=lambda: MappingProxyType({})
    )
    ao_tile_groups: tuple[AoAdjointTileGroup, ...] = ()
    arena: AffineArenaPlan | None = None


def _state_fingerprint(state: _ScheduleBuildState) -> str:
    payload = {
        "program": state.program.logical_hash,
        "nodes": len(state.nodes),
        "cse_removed": state.cse_nodes_removed,
        "varying": len(state.varying),
        "matrix_tiles": sorted(
            state.positions[n] for n in state.matrix_tiles if n in state.positions
        ),
        "cooperative": sorted(
            state.positions[n]
            for n in state.cooperative_reductions
            if n in state.positions
        ),
        "absorbed": sorted(
            state.positions[n] for n in state.absorbed if n in state.positions
        ),
        "epilogue_splits": sorted(
            (state.positions[n], spec.total_interleaved_sums, spec.accumulator_limit)
            for n, spec in state.epilogue_splits.items()
            if n in state.positions
        ),
        "ao_tiles": sorted(
            (state.positions[n], spec.shared_words, spec.register_bucket)
            for n, spec in state.ao_tiles.items()
            if n in state.positions
        ),
        "ao_groups": [
            (g.group_id, g.register_bucket, len(g.members), g.max_shared_words)
            for g in state.ao_tile_groups
        ],
        "arena": (
            None
            if state.arena is None
            else (
                state.arena.slots_before_reuse,
                state.arena.slots_after_reuse,
                len(state.arena.shared_slots),
                len(state.arena.varying_slots),
                state.arena.cross_size_merges,
                len(state.arena.inplace_donors),
            )
        ),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _pass_cse_and_canonicalize(state: _ScheduleBuildState) -> _ScheduleBuildState:
    """Deduplicate identical pure subexpressions while retaining AD definitions."""
    if not state.policy.cse:
        return state
    before = len(state.program.nodes)
    deduplicated = rewrite(state.program, "exact_cse")
    after = len(deduplicated.nodes)
    return replace(
        state,
        program=deduplicated,
        cse_nodes_removed=before - after,
    )


def _pass_order_and_validate(state: _ScheduleBuildState) -> _ScheduleBuildState:
    """Validate affine primitive/dtype/domain contracts and establish node order."""
    program = state.program
    backend_label = "affine CUDA" if state.backend == "cuda" else "host affine lowering"
    if state.symmetric_outputs - program.outputs.keys():
        raise ValueError("affine symmetric publication references an unknown output")
    for output in state.symmetric_outputs:
        axes = program.outputs[output].spec.indices
        if len(axes) != 2 or axes[0].space != axes[1].space:
            raise ValueError("affine symmetric publication requires a square matrix")
    nodes = program.nodes
    if state.first_outputs:
        if set(state.first_outputs) - program.outputs.keys():
            raise ValueError("affine evaluation order references an unknown output")
        roots = tuple(
            program.outputs[output]
            for output in (*state.first_outputs, *program.outputs)
        )
        nodes = _topological((*roots, *nodes))
    positions = {node: index for index, node in enumerate(nodes)}
    inputs = tuple(
        sorted(
            (node for node in nodes if node.op == "input"),
            key=lambda node: node.attrs["name"],
        )
    )
    if len({node.attrs["name"] for node in inputs}) != len(inputs):
        raise ValueError(f"{backend_label} requires unique input definitions")
    dims_map: dict[Node, tuple[str, ...]] = {}
    for node in nodes:
        if (
            node.spec.dtype != "float64"
            or (not state.allow_symmetries and node.spec.symmetries)
            or node.op not in AFFINE_PRIMITIVES
        ):
            raise ValueError(f"unqualified {backend_label} primitive/dtype: {node.op}")
        if node.op == "reduce" and node.attrs.get("operation", "sum") != "sum":
            raise ValueError(f"{backend_label} supports only sum reductions")
        dims_map[node] = _node_dims(node, state.extents, backend_label=backend_label)
    return replace(
        state,
        nodes=tuple(nodes),
        positions=MappingProxyType(positions),
        inputs=inputs,
        outputs=frozenset(program.outputs.values()),
        node_dims=MappingProxyType(dims_map),
    )


def _pass_batch_invariance(state: _ScheduleBuildState) -> _ScheduleBuildState:
    """Partition nodes into RHS-invariant (shared) versus lane-varying subgraphs."""
    batched = bool(state.right_inputs)
    if not batched:
        return replace(state, batched=False, varying=frozenset())
    varying: set[Node] = set()
    for node in state.nodes:
        if node.attrs.get("name") in state.right_inputs or any(
            source in varying for source in node.inputs
        ):
            varying.add(node)
    return replace(state, batched=True, varying=frozenset(varying))


def _pass_tile_and_reduction_plan(state: _ScheduleBuildState) -> _ScheduleBuildState:
    """Select shared-memory 2D matrix tiles and block-cooperative 1D reductions."""
    if state.backend != "cuda":
        return state
    policy = state.policy
    target = policy.target
    matrix_tiles: dict[Node, MatrixTileSpec] = {}
    if (
        policy.tiled_matrix_products
        and target.matrix_tile_shared_bytes <= target.max_shared_bytes
    ):
        for node in state.nodes:
            axes = matrix_axes(node)
            if axes is not None:
                matrix_tiles[node] = MatrixTileSpec(
                    axes=axes,
                    tile=target.matrix_tile,
                    shared_bytes=target.matrix_tile_shared_bytes,
                )

    cooperative: dict[Node, CooperativeReductionSpec] = {}
    if policy.parallel_scalar_reduction or policy.parallel_output_reduction:
        for node in state.nodes:
            if node in matrix_tiles:
                continue
            enabled = (
                policy.parallel_output_reduction
                if node.spec.indices
                else policy.parallel_scalar_reduction
            )
            if not enabled or node.op not in ("einsum", "reduce"):
                continue
            if not (0 < len(node.inputs) <= 4):
                continue
            labels = (
                (tuple(range(len(node.inputs[0].spec.indices))),)
                if node.op == "reduce"
                else node.attrs["labels"]
            )
            output_labels = (
                tuple(axis for axis in labels[0] if axis not in node.attrs["axes"])
                if node.op == "reduce"
                else node.attrs["output"]
            )
            dimensions_by_label = {
                label: extent
                for source, source_labels in zip(node.inputs, labels, strict=True)
                for label, extent in zip(
                    source_labels, state.node_dims[source], strict=True
                )
            }
            reduced = dimensions_by_label.keys() - set(output_labels)
            if len(reduced) == 1:
                cooperative[node] = CooperativeReductionSpec(
                    labels=labels,
                    output_labels=output_labels,
                    dimensions_by_label=MappingProxyType(dimensions_by_label),
                    reduced_label=next(iter(reduced)),
                    threads=target.cooperative_threads,
                )

    return replace(
        state,
        matrix_tiles=MappingProxyType(matrix_tiles),
        cooperative_reductions=MappingProxyType(cooperative),
    )


def _pass_fusion_plan(state: _ScheduleBuildState) -> _ScheduleBuildState:
    """Identify single-consumer elementwise and contraction-epilogue fusions."""
    policy = state.policy
    uses = Counter(source for node in state.nodes for source in node.inputs)
    absorbed_set: set[Node] = set()
    if policy.fuse_elementwise:
        for node in state.nodes:
            if node.op not in ("add", "multiply"):
                continue
            for source in node.inputs:
                if source in state.outputs or uses[source] != 1:
                    continue
                if state.node_dims[source] != state.node_dims[node]:
                    continue
                if source.op in ("constant", "add", "multiply"):
                    # Keep shared non-constant intermediates materialized if a
                    # varying consumer would otherwise recompute them per lane.
                    if (
                        state.batched
                        and source.op != "constant"
                        and source not in state.varying
                        and node in state.varying
                    ):
                        continue
                    absorbed_set.add(source)
                elif (
                    policy.fuse_contraction_epilogues
                    and source.op in ("einsum", "reduce")
                    and source not in state.cooperative_reductions
                    and source not in state.matrix_tiles
                ):
                    if (
                        state.batched
                        and source not in state.varying
                        and node in state.varying
                    ):
                        continue
                    absorbed_set.add(source)

    def _leaves(node: Node) -> list[Node]:
        if node in absorbed_set:
            return [leaf for source in node.inputs for leaf in _leaves(source)]
        return [node]

    kernel_inputs: dict[Node, tuple[Node, ...]] = {}
    for node in state.nodes:
        if any(source in absorbed_set for source in node.inputs):
            kernel_inputs[node] = tuple(
                dict.fromkeys(
                    leaf for source in node.inputs for leaf in _leaves(source)
                )
            )
        else:
            kernel_inputs[node] = node.inputs

    materialized = tuple(
        node for node in state.nodes if node.op != "input" and node not in absorbed_set
    )

    # Shared values needed by lane-dependent materialized kernels still inhabit
    # the shared scratch partition; only the shared-output-only subgraph can be
    # skipped when lanes.shared_ready is true.
    needed: set[Node] = set(state.varying) - absorbed_set
    for node in reversed(state.nodes):
        if node in needed:
            needed.update(kernel_inputs[node])

    return replace(
        state,
        absorbed=frozenset(absorbed_set),
        kernel_inputs=MappingProxyType(kernel_inputs),
        materialized_nodes=materialized,
        needed_for_varying=frozenset(needed),
    )


def _collect_interleaved_epilogue_reductions(
    root: Node,
    state: _ScheduleBuildState,
) -> dict[str, list[Node]]:
    """Collect single- and multi-axis reductions inside a fused elementwise tree, by extent tuple."""
    by_extent: dict[str, list[Node]] = {}
    seen: set[Node] = set()

    def walk(node: Node) -> None:
        if node in seen:
            return
        seen.add(node)
        if node is not root and node not in state.absorbed:
            return
        if node.op in ("einsum", "reduce"):
            if node.op == "reduce":
                labels = (tuple(range(len(node.inputs[0].spec.indices))),)
                output_labels = tuple(
                    axis for axis in labels[0] if axis not in node.attrs["axes"]
                )
            else:
                labels = node.attrs["labels"]
                output_labels = node.attrs["output"]
            dims_by_label = {
                label: extent
                for operand, source_labels in zip(node.inputs, labels, strict=True)
                for label, extent in zip(
                    source_labels, state.node_dims[operand], strict=True
                )
            }
            reduced = sorted(dims_by_label.keys() - set(output_labels))
            if reduced:
                # Single-axis reductions retain the bare extent string key (e.g.
                # "shape.nao"); multi-axis reductions group by their ordered
                # reduced-extent tuple so shared operands (e.g. AO density
                # matrices in bilinear point-grid contractions) are read once.
                extent_key = ", ".join(dims_by_label[label] for label in reduced)
                by_extent.setdefault(extent_key, []).append(node)
            return
        for child in node.inputs:
            walk(child)

    walk(root)
    return by_extent


def _analyze_ao_adjoint_tile(
    root: Node,
    state: _ScheduleBuildState,
    *,
    strict: bool,
) -> AoAdjointTileSpec | None:
    """Analyze whether a varying point/AO output admits shared-memory AO tiling."""
    uses = Counter(source for node in state.nodes for source in node.inputs)
    if uses[root] or state.node_dims[root] != ("shape.points", "shape.nao"):
        if strict:
            raise ValueError("tiled AO adjoints require terminal point/AO outputs")
        return None
    target = state.policy.target
    leaves = set(state.kernel_inputs[root])
    panels: set[tuple[Node, Node | None, Fraction]] = set()
    matrices: set[tuple[Node, bool]] = set()
    sum_count = 0
    seen: set[Node] = set()

    def walk(node: Node) -> bool:
        nonlocal sum_count
        if node in seen:
            return True
        seen.add(node)
        if node is not root and node in leaves:
            if strict:
                raise ValueError("unsupported direct operand in tiled AO epilogue")
            return False
        if node.op in ("einsum", "reduce"):
            if (
                node.op != "einsum"
                or len(node.inputs) != 3
                or node.attrs["output"] not in ((0, 1), (0, 2))
            ):
                if strict:
                    raise ValueError(
                        "AO adjoint tile requires a weighted point/AO contraction"
                    )
                return False
            weight_indices, first_indices, second_indices = node.attrs["labels"]
            weight, first, second = node.inputs
            output_ao = node.attrs["output"][1]
            contraction_ao = 3 - output_ao
            ao_first = first_indices == (0, contraction_ao)
            ao, matrix = (first, second) if ao_first else (second, first)
            ao_indices, matrix_indices = (
                (first_indices, second_indices)
                if ao_first
                else (second_indices, first_indices)
            )
            if (
                weight_indices != (0,)
                or ao_indices != (0, contraction_ao)
                or matrix_indices
                not in ((output_ao, contraction_ao), (contraction_ao, output_ao))
                or any(
                    tuple(axis.space.name for axis in operand.spec.indices) != expected
                    for operand, expected in (
                        (weight, ("point",)),
                        (ao, ("point", "ao")),
                        (matrix, ("ao", "ao")),
                    )
                )
            ):
                if strict:
                    raise ValueError("unsupported AO adjoint tile operand layout")
                return False
            column = matrix_indices[1] == contraction_ao
            matrices.add((matrix, column))
            coeff = Fraction(*node.attrs["coefficient"])
            panel_key = (ao, weight, coeff) if ao_first else (ao, None, Fraction(1))
            panels.add(panel_key)
            sum_count += 1
            return True
        if node.op in ("constant", "add", "multiply"):
            return all(walk(child) for child in node.inputs)
        if strict:
            raise ValueError("unsupported direct operand in tiled AO epilogue")
        return False

    if not walk(root):
        return None
    if sum_count == 0:
        if strict:
            raise ValueError("tiled AO adjoint output has no AO reduction")
        return None
    matrix_count = sum(
        target.ao_tile_rights if matrix in state.varying else 1
        for matrix, _ in matrices
    )
    panel_count = sum(
        target.ao_tile_rights
        if (ao in state.varying or (weight is not None and weight in state.varying))
        else 1
        for ao, weight, _ in panels
    )
    shared_words = target.ao_tile_shared_words(matrix_count, panel_count)
    shared_bytes = shared_words * 8
    if shared_bytes > target.max_shared_bytes:
        if strict:
            raise ValueError(
                f"AO adjoint tile shared memory {shared_bytes} exceeds limit "
                f"{target.max_shared_bytes}"
            )
        return None
    bucket_limit = target.effective_tile_group_accumulator_limit
    register_bucket = (sum_count - 1) // bucket_limit
    return AoAdjointTileSpec(
        output_node=root,
        sum_count=sum_count,
        matrix_tiles=matrix_count,
        panel_tiles=panel_count,
        shared_words=shared_words,
        shared_bytes=shared_bytes,
        register_bucket=register_bucket,
    )


def _pass_register_and_tile_split_plan(
    state: _ScheduleBuildState,
) -> _ScheduleBuildState:
    """Split heavy epilogue loops and AO tile launches by register and SMEM budgets."""
    if state.backend != "cuda":
        return state
    policy = state.policy
    target = policy.target
    cuda_info = (
        target.cuda_target
        if target.cuda_target is not None
        else cuda_target_info(target.cuda_arch or "sm_80")
    )
    epilogue_block_threads = target.epilogue_threads
    acc_limit = target.effective_accumulator_limit
    # Clamp accumulator limit against target SM register residency via the
    # shared StaticCudaCost model using the actual add-root epilogue block
    # size (128 threads; cooperative_threads applies only to cooperative
    # reduction kernels) so large custom register budgets never admit a
    # zero-residency launch shape.
    while acc_limit > 1:
        est_regs = (
            target.base_registers_per_thread
            + acc_limit * target.registers_per_accumulator
        )
        cost = static_cuda_cost(
            GpuProfitability(estimated_registers_per_thread=est_regs),
            cuda_info,
            epilogue_block_threads,
        )
        if cost.resident_blocks_per_sm_upper_bound > 0:
            break
        acc_limit -= 1
    interleave_enabled = policy.interleave_epilogue_reductions or state.batched

    epilogue_splits: dict[Node, EpilogueSplitSpec] = {}
    if (
        interleave_enabled
        and policy.fuse_elementwise
        and policy.fuse_contraction_epilogues
    ):
        for node in state.materialized_nodes:
            if node.op not in ("constant", "add", "multiply"):
                continue
            by_extent = _collect_interleaved_epilogue_reductions(node, state)
            if not by_extent:
                continue
            chunks: dict[str, tuple[int, ...]] = {}
            max_chunk = 0
            total = 0
            for extent, reductions in by_extent.items():
                counts = tuple(
                    min(acc_limit, len(reductions) - start)
                    for start in range(0, len(reductions), acc_limit)
                )
                chunks[extent] = counts
                max_chunk = max(max_chunk, max(counts))
                total += len(reductions)
            estimated_regs = (
                target.base_registers_per_thread
                + max_chunk * target.registers_per_accumulator
            )
            split_cost = static_cuda_cost(
                GpuProfitability(estimated_registers_per_thread=estimated_regs),
                cuda_info,
                epilogue_block_threads,
            )
            if split_cost.resident_blocks_per_sm_upper_bound == 0:
                raise ValueError(
                    "CUDA target resource limits cannot admit even one resident "
                    f"epilogue block ({epilogue_block_threads} threads, "
                    f"{estimated_regs} registers/thread on {cuda_info.architecture})"
                )
            epilogue_splits[node] = EpilogueSplitSpec(
                accumulator_limit=acc_limit,
                total_interleaved_sums=total,
                chunk_counts_by_extent=MappingProxyType(chunks),
                estimated_peak_registers=estimated_regs,
                occupancy_upper_bound=split_cost.occupancy_upper_bound,
                limiting_resources=split_cost.limiting_resources,
            )

    ao_tiles: dict[Node, AoAdjointTileSpec] = {}
    ao_tile_groups: list[AoAdjointTileGroup] = []
    if policy.tiled_ao_adjoints:
        if not (
            state.batched
            and policy.fuse_elementwise
            and policy.fuse_contraction_epilogues
        ):
            if state.strict_ao_tiles:
                raise ValueError(
                    "AO adjoint tiles require right-batched contraction epilogues"
                )
        else:
            for node in state.materialized_nodes:
                if node not in state.outputs or node not in state.varying:
                    continue
                if node.op not in ("constant", "add", "multiply"):
                    if state.strict_ao_tiles:
                        raise ValueError("unsupported right-lane AO adjoint output")
                    continue
                spec = _analyze_ao_adjoint_tile(
                    node, state, strict=state.strict_ao_tiles
                )
                if spec is not None:
                    ao_tiles[node] = spec
            if state.strict_ao_tiles and ao_tiles.keys() != (
                state.outputs & state.varying
            ):
                raise ValueError("unsupported right-lane AO adjoint output")

            buckets: dict[int, list[Node]] = defaultdict(list)
            for node in state.materialized_nodes:
                if node in ao_tiles:
                    buckets[ao_tiles[node].register_bucket].append(node)
            for group_id, (bucket, members) in enumerate(sorted(buckets.items())):
                max_words = max(ao_tiles[m].shared_words for m in members)
                max_shared = max_words * 8
                est_tile_regs = (
                    target.base_registers_per_thread
                    + (bucket + 1)
                    * target.effective_tile_group_accumulator_limit
                    * target.registers_per_accumulator
                )
                tile_cost = static_cuda_cost(
                    GpuProfitability(
                        compiled_registers_per_thread=min(
                            est_tile_regs, cuda_info.maximum_registers_per_thread
                        ),
                        shared_bytes=max_shared,
                    ),
                    cuda_info,
                    target.ao_tile_threads,
                )
                ao_tile_groups.append(
                    AoAdjointTileGroup(
                        group_id=group_id,
                        register_bucket=bucket,
                        members=tuple(members),
                        max_shared_words=max_words,
                        max_shared_bytes=max_shared,
                        occupancy_upper_bound=tile_cost.occupancy_upper_bound,
                        limiting_resources=tile_cost.limiting_resources,
                    )
                )

    return replace(
        state,
        epilogue_splits=MappingProxyType(epilogue_splits),
        ao_tiles=MappingProxyType(ao_tiles),
        ao_tile_groups=tuple(ao_tile_groups),
    )


def _elementwise_only_operands(root: Node, state: _ScheduleBuildState) -> set[Node]:
    """Return materialized leaf inputs of ``root`` accessed ONLY at ``[position]``.

    A donor buffer can be overwritten in-place by an elementwise ``add`` kernel
    only if no thread ever reads that donor at a different flat coordinate
    (which happens if the donor feeds a fused ``einsum``/``reduce``/``transpose``/
    ``broadcast`` inside the same kernel).
    """
    leaves = set(state.kernel_inputs[root])
    non_elementwise: set[Node] = set()

    def mark_all_leaves(node: Node) -> None:
        if node in leaves:
            non_elementwise.add(node)
            return
        if node in state.absorbed:
            for child in node.inputs:
                mark_all_leaves(child)

    def walk(node: Node) -> None:
        if node is not root and node in leaves:
            return
        if node.op in ("einsum", "reduce", "transpose", "broadcast"):
            for child in node.inputs:
                mark_all_leaves(child)
            return
        for child in node.inputs:
            walk(child)

    walk(root)
    return leaves - non_elementwise


def _plan_partition_slots(
    partition: str,
    partition_nodes: tuple[Node, ...],
    last_use: Mapping[Node, int],
    state: _ScheduleBuildState,
) -> tuple[tuple[AffineArenaSlot, ...], dict[Node, int], dict[Node, Node], int]:
    """Assign liveness-reused (and optionally cross-size coalesced) slots for one partition."""
    policy = state.policy
    if not partition_nodes:
        return (), {}, {}, 0

    # Baseline (no reuse): one dedicated slot per materialized node.
    if not policy.reuse_intermediate_storage:
        slots: list[AffineArenaSlot] = []
        assignment: dict[Node, int] = {}
        for slot_id, node in enumerate(partition_nodes):
            idx = state.positions[node]
            shape = tuple(sorted(state.node_dims[node]))
            slots.append(
                AffineArenaSlot(
                    partition=partition,
                    slot_id=slot_id,
                    member_indices=(idx,),
                    representative_indices=(idx,),
                    symbolic_shapes=(shape,),
                )
            )
            assignment[node] = slot_id
        return tuple(slots), assignment, {}, 0

    # Phase A: Exact symbolic-shape liveness coloring with optional race-free inplace_add.
    # Each slot tracks (slot_id, live_through_pos, current_owner_node, intervals, members, shape).
    same_shape_slots: dict[tuple[str, ...], list[int]] = defaultdict(list)
    slot_live_through: list[int] = []
    slot_current_owner: list[Node] = []
    slot_intervals: list[list[tuple[int, int]]] = []
    slot_members: list[list[int]] = []
    slot_shape: list[tuple[str, ...]] = []
    node_to_slot: dict[Node, int] = {}
    inplace_donors: dict[Node, Node] = {}

    for node in partition_nodes:
        birth = state.positions[node]
        death = last_use[node]
        shape = tuple(sorted(state.node_dims[node]))
        donors: set[Node] = set()
        if policy.inplace_add and node.op == "add":
            safe_leaves = _elementwise_only_operands(node, state)
            for source in state.kernel_inputs[node]:
                if (
                    source in safe_leaves
                    and source.op != "input"
                    and source not in state.outputs
                    and source in node_to_slot
                    and last_use[source] == birth
                    and state.node_dims[source] == state.node_dims[node]
                ):
                    donors.add(source)

        chosen_slot: int | None = None
        for slot_id in same_shape_slots[shape]:
            live_end = slot_live_through[slot_id]
            owner = slot_current_owner[slot_id]
            if live_end < birth:
                chosen_slot = slot_id
                break
            if live_end == birth and owner in donors:
                chosen_slot = slot_id
                inplace_donors[node] = owner
                break

        if chosen_slot is None:
            chosen_slot = len(slot_shape)
            same_shape_slots[shape].append(chosen_slot)
            slot_live_through.append(death)
            slot_current_owner.append(node)
            slot_intervals.append([(birth, death)])
            slot_members.append([birth])
            slot_shape.append(shape)
        else:
            slot_live_through[chosen_slot] = death
            slot_current_owner[chosen_slot] = node
            slot_intervals[chosen_slot].append((birth, death))
            slot_members[chosen_slot].append(birth)
        node_to_slot[node] = chosen_slot

    # Phase B: Optional cross-size symbolic slot coalescing (strictly disjoint intervals).
    # Mirrors tensor/native_arena.py: merging disjoint slots of different runtime
    # shapes takes runtime std::max(size_a, size_b) <= size_a + size_b for all shapes.
    cross_size_merges = 0
    if policy.cross_size_arena_reuse and len(slot_shape) > 1:
        groups: list[list[int]] = []
        group_intervals: list[list[tuple[int, int]]] = []
        remap: dict[int, int] = {}
        for slot_id in range(len(slot_shape)):
            my_intervals = slot_intervals[slot_id]
            for group_id, occupied in enumerate(group_intervals):
                if all(
                    last < first_other or last_other < first
                    for first, last in my_intervals
                    for first_other, last_other in occupied
                ):
                    groups[group_id].append(slot_id)
                    occupied.extend(my_intervals)
                    remap[slot_id] = group_id
                    cross_size_merges += 1
                    break
            else:
                remap[slot_id] = len(groups)
                groups.append([slot_id])
                group_intervals.append(list(my_intervals))
        final_slots: list[AffineArenaSlot] = []
        for group_id, member_slots in enumerate(groups):
            members = tuple(
                sorted(idx for sid in member_slots for idx in slot_members[sid])
            )
            # Pick one representative node index per distinct symbolic shape so
            # C++ reserve_slot(...) evaluates std::max over the minimal shape set.
            rep_by_shape: dict[tuple[str, ...], int] = {}
            for sid in member_slots:
                rep_by_shape.setdefault(slot_shape[sid], slot_members[sid][0])
            ordered_shapes = tuple(sorted(rep_by_shape))
            final_slots.append(
                AffineArenaSlot(
                    partition=partition,
                    slot_id=group_id,
                    member_indices=members,
                    representative_indices=tuple(
                        rep_by_shape[sh] for sh in ordered_shapes
                    ),
                    symbolic_shapes=ordered_shapes,
                )
            )
        final_assignment = {node: remap[sid] for node, sid in node_to_slot.items()}
        return tuple(final_slots), final_assignment, inplace_donors, cross_size_merges

    final_slots = [
        AffineArenaSlot(
            partition=partition,
            slot_id=sid,
            member_indices=tuple(slot_members[sid]),
            representative_indices=(slot_members[sid][0],),
            symbolic_shapes=(slot_shape[sid],),
        )
        for sid in range(len(slot_shape))
    ]
    return tuple(final_slots), node_to_slot, inplace_donors, 0


def _pass_arena_reuse_plan(state: _ScheduleBuildState) -> _ScheduleBuildState:
    """Compute post-fusion lifetimes via common.storage and plan arena slots."""
    materialized_set = set(state.materialized_nodes)
    # Build BufferValue / BufferOp records over the exact materialized execution
    # sequence so common.storage.analyze_lifetimes owns all lifetime intervals.
    values = [
        BufferValue(
            state.positions[node],
            8,
            state.backend,
            compiler_owned=node.op != "input",
        )
        for node in state.nodes
        if node.op == "input" or node in materialized_set
    ]
    ops = [
        BufferOp(
            state.positions[node],
            ()
            if node.op == "input"
            else tuple(state.positions[src] for src in state.kernel_inputs[node]),
            () if node.op == "input" else (state.positions[node],),
            MemoryEffect.EXPLICIT,
        )
        for node in state.nodes
        if node.op == "input" or node in materialized_set
    ]
    input_ids = tuple(state.positions[node] for node in state.inputs)
    # Outputs stay live through publication; shared values needed by varying
    # kernels stay live through the entire launch so all right lanes read them.
    retained = list(state.program.outputs.values())
    if state.batched:
        for node in state.materialized_nodes:
            if node not in state.varying and node in state.needed_for_varying:
                retained.append(node)
    output_ids = tuple(dict.fromkeys(state.positions[node] for node in retained))

    lifetimes = analyze_lifetimes(
        values,
        ops,
        inputs=input_ids,
        outputs=output_ids,
    )
    # Map common.storage 1-based phase index back to node position in state.nodes.
    # analyze_lifetimes uses phase = 1..len(ops) and end = len(ops) + 1 for live outputs.
    op_positions: list[int] = []
    for op in ops:
        if not isinstance(op.key, int):
            raise TypeError(
                f"expected integer operation key, got {type(op.key).__name__}"
            )
        op_positions.append(op.key)
    num_nodes = len(state.nodes)
    last_use_by_pos: dict[int, int] = {}
    for item in lifetimes.ranges:
        owner = item.owner
        if not isinstance(owner, int):
            raise TypeError(
                f"expected integer lifetime owner, got {type(owner).__name__}"
            )
        if item.last_phase > len(op_positions):
            last_use_by_pos[owner] = num_nodes
        elif item.last_phase >= 1:
            last_use_by_pos[owner] = op_positions[item.last_phase - 1]
        else:
            last_use_by_pos[owner] = owner
    last_use = {
        node: last_use_by_pos.get(state.positions[node], state.positions[node])
        for node in state.materialized_nodes
    }

    if state.batched:
        shared_nodes = tuple(
            node for node in state.materialized_nodes if node not in state.varying
        )
        varying_nodes = tuple(
            node for node in state.materialized_nodes if node in state.varying
        )
    else:
        shared_nodes = state.materialized_nodes
        varying_nodes = ()

    shared_slots, shared_assign, shared_donors, shared_merges = _plan_partition_slots(
        "shared", shared_nodes, last_use, state
    )
    varying_slots, varying_assign, varying_donors, varying_merges = (
        _plan_partition_slots("varying", varying_nodes, last_use, state)
    )

    node_slot: dict[Node, tuple[str, int]] = {}
    for node, sid in shared_assign.items():
        node_slot[node] = ("shared", sid)
    for node, sid in varying_assign.items():
        node_slot[node] = ("varying", sid)
    all_donors = {**shared_donors, **varying_donors}

    arena = AffineArenaPlan(
        shared_slots=shared_slots,
        varying_slots=varying_slots,
        node_slot=MappingProxyType(node_slot),
        inplace_donors=MappingProxyType(all_donors),
        slots_before_reuse=len(state.materialized_nodes),
        slots_after_reuse=len(shared_slots) + len(varying_slots),
        cross_size_merges=shared_merges + varying_merges,
    )
    return replace(state, arena=arena)


def _affine_pass_manager() -> PassManager[_ScheduleBuildState]:
    return PassManager(
        name="tensor.affine_schedule",
        version=1,
        stages=(
            PassStage(
                "cse_and_canonicalize",
                1,
                _pass_cse_and_canonicalize,
                invalidates=("liveness", "fusion", "arena"),
            ),
            PassStage(
                "order_and_validate",
                1,
                _pass_order_and_validate,
                invalidates=("liveness", "arena"),
            ),
            PassStage(
                "batch_invariance",
                1,
                _pass_batch_invariance,
                requires=("order_and_validate",),
            ),
            PassStage(
                "tile_and_reduction_plan",
                1,
                _pass_tile_and_reduction_plan,
                requires=("order_and_validate",),
            ),
            PassStage(
                "fusion_plan",
                1,
                _pass_fusion_plan,
                requires=("batch_invariance", "tile_and_reduction_plan"),
                invalidates=("liveness", "arena"),
            ),
            PassStage(
                "register_and_tile_split_plan",
                1,
                _pass_register_and_tile_split_plan,
                requires=("fusion_plan",),
            ),
            PassStage(
                "arena_reuse_plan",
                1,
                _pass_arena_reuse_plan,
                requires=("fusion_plan",),
            ),
        ),
        fingerprint=_state_fingerprint,
    )


def plan_affine_schedule(
    program: Program,
    *,
    name: str,
    extents: Mapping[str, str],
    backend: str = "cuda",
    policy: AffineSchedulePolicy = AFFINE_BASELINE_POLICY,
    first_outputs: Sequence[str] = (),
    symmetric_outputs: Sequence[str] = (),
    authenticated_inputs: Sequence[str] = (),
    right_inputs: Sequence[str] = (),
    strict_ao_tiles: bool = False,
    allow_symmetries: bool = True,
    disabled_passes: Sequence[str] = (),
    stop_after: str | None = None,
) -> AffineProgramSchedule:
    """Run the composable affine middle-end pass pipeline on one TensorIR Program.

    Returns an immutable ``AffineProgramSchedule`` describing every pass
    decision (CSE, ordering, multi-RHS invariance, shared-memory tiling,
    cooperative reductions, fusion, register-budget splitting, and partitioned
    cross-size arena allocation) without emitting target source text.
    """
    if not isinstance(program, Program):
        raise TypeError("plan_affine_schedule requires a TensorIR Program")
    if backend not in ("cuda", "host"):
        raise ValueError(f"unsupported affine backend: {backend!r}")
    if not isinstance(policy, AffineSchedulePolicy):
        raise TypeError("policy must be an AffineSchedulePolicy")
    if re.fullmatch(r"[A-Za-z_]\w*", name, flags=re.ASCII) is None:
        raise ValueError(f"invalid affine program identifier: {name!r}")

    input_names = {node.attrs["name"] for node in program.nodes if node.op == "input"}
    auth_set = frozenset(authenticated_inputs)
    right_set = frozenset(right_inputs)
    if auth_set - input_names:
        raise ValueError(
            "authenticated affine input references an unknown map or input"
        )
    if right_set - input_names:
        raise ValueError(
            "authenticated affine input references an unknown map or input"
        )

    initial = _ScheduleBuildState(
        name=name,
        backend=backend,
        original_program=program,
        program=program,
        policy=policy,
        extents=MappingProxyType(dict(extents)),
        first_outputs=tuple(first_outputs),
        symmetric_outputs=frozenset(symmetric_outputs),
        authenticated_inputs=auth_set,
        right_inputs=right_set,
        strict_ao_tiles=strict_ao_tiles,
        allow_symmetries=allow_symmetries,
    )
    run = _affine_pass_manager().run(
        initial,
        disabled=disabled_passes,
        stop_after=stop_after,
    )
    final = run.value
    arena = final.arena
    if arena is None:
        # Provide a minimal unallocated arena record if stop_after halted early.
        arena = AffineArenaPlan(
            shared_slots=(),
            varying_slots=(),
            node_slot=MappingProxyType({}),
            inplace_donors=MappingProxyType({}),
            slots_before_reuse=len(final.materialized_nodes),
            slots_after_reuse=len(final.materialized_nodes),
            cross_size_merges=0,
        )
    return AffineProgramSchedule(
        name=name,
        backend=backend,
        original_logical_hash=program.logical_hash,
        program=final.program,
        policy=policy,
        extents=final.extents,
        nodes=final.nodes,
        positions=final.positions,
        inputs=final.inputs,
        outputs=final.outputs,
        node_dims=final.node_dims,
        symmetric_outputs=final.symmetric_outputs,
        authenticated_inputs=final.authenticated_inputs,
        right_inputs=final.right_inputs,
        batched=final.batched,
        varying=final.varying,
        needed_for_varying=final.needed_for_varying,
        matrix_tiles=final.matrix_tiles,
        cooperative_reductions=final.cooperative_reductions,
        absorbed=final.absorbed,
        kernel_inputs=final.kernel_inputs,
        materialized_nodes=final.materialized_nodes,
        epilogue_splits=final.epilogue_splits,
        ao_tiles=final.ao_tiles,
        ao_tile_groups=final.ao_tile_groups,
        arena=arena,
        cse_nodes_removed=final.cse_nodes_removed,
        pass_pipeline_identity=run.pipeline_identity,
        pass_records=run.records,
    )
