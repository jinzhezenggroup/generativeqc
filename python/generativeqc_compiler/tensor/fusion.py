"""Universal elementwise fusion analysis for TensorIR programs.

This module provides a backend-neutral, legality-checked fusion planner that
identifies single-consumer elementwise producer/consumer chains in a TensorIR
:class:`~generativeqc_compiler.tensor.program.Program`.  Both CPU and CUDA AOT
emitters (such as :mod:`~generativeqc_compiler.tensor.runtime_aot`) consume the
resulting :class:`ElementwiseFusionPlan` to:

1. Compute entire elementwise subgraphs in registers / scalar temporaries
   without writing or reading intermediate buffers.
2. Eliminate arena slots for absorbed intermediate nodes via
   :func:`~generativeqc_compiler.tensor.native_arena.plan_symbolic_arena`.
3. Preserve exact SSA evaluation order (no algebraic reassociation) and
   fail-closed domain checks for ``divide``, ``power``, ``sqrt``, ``log``, and
   ``scaled_bilinear``.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from generativeqc_compiler.common.provenance import canonical_hash

from .program import Program

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping, Sequence

    from .ir import Node

# Elementwise TensorIR primitives eligible for single-consumer fusion into a
# same-shape consumer loop/kernel.  Constant nodes are only admitted as
# absorbed producers when they are scalar or uniform (handled via
# `_is_uniform_constant`), never identity matrices or general dense tables.
FUSIBLE_ELEMENTWISE_OPS: frozenset[str] = frozenset(
    (
        "add",
        "multiply",
        "divide",
        "power",
        "sqrt",
        "exp",
        "log",
        "scaled_bilinear",
        "stop_gradient",
    )
)


def _is_uniform_constant(node: Node) -> bool:
    """Return True when ``node`` is a scalar or uniform floating constant."""
    if node.op != "constant":
        return False
    values = node.attrs.get("values", ())
    if not values:
        return False
    first = values[0]
    return all(item == first for item in values)


@dataclass(frozen=True)
class FusedElementwiseGroup:
    """One fused elementwise subgraph rooted at a materialized consumer node.

    Attributes:
        root: Materialized TensorIR output node of the fused kernel/loop.
        members: Topologically ordered sequence of nodes computed inside this
            fused group, ending with ``root``.
        absorbed: Intermediate producer nodes absorbed into this group (all
            ``members`` except ``root``).
        external_inputs: Ordered unique materialized nodes read by the group.
        depth: Maximum DAG depth from an external input/constant to ``root``.
    """

    root: Node
    members: tuple[Node, ...]
    absorbed: frozenset[Node]
    external_inputs: tuple[Node, ...]
    depth: int

    @property
    def launches_eliminated(self) -> int:
        """Number of standalone loops/kernels eliminated by fusing this group."""
        return len(self.absorbed)

    @property
    def is_full_reduce(self) -> bool:
        """Return True when this group fuses an elementwise DAG into a scalar reduce."""
        return self.root.op == "reduce"

    @property
    def has_nonscalar_broadcast(self) -> bool:
        """Return True when any absorbed broadcast requires coordinate decoding."""
        return any(
            m.op == "broadcast" and bool(m.attrs.get("axes", ())) for m in self.members
        )

    @property
    def has_indexed_view(self) -> bool:
        """Return True when any absorbed broadcast or transpose requires coordinates."""
        return self.has_nonscalar_broadcast or any(
            m.op == "transpose" for m in self.members
        )


@dataclass(frozen=True)
class ElementwiseFusionPlan:
    """Immutable elementwise fusion plan over an ordered TensorIR node sequence.

    Attributes:
        program_identity: Logical hash of the source TensorIR program.
        groups: Mapping from each fused root node to its
            :class:`FusedElementwiseGroup`.
        absorbed: Union of all absorbed intermediate nodes across all groups.
        owner_of: Mapping from each absorbed node to its owning fused root.
        identity: Deterministic canonical hash of the fusion decisions.
    """

    program_identity: str
    groups: Mapping[Node, FusedElementwiseGroup]
    absorbed: frozenset[Node]
    owner_of: Mapping[Node, Node]
    identity: str

    @property
    def fused_group_count(self) -> int:
        return len(self.groups)

    @property
    def absorbed_count(self) -> int:
        return len(self.absorbed)

    def to_payload(self, nodes: Sequence[Node]) -> dict[str, Any]:
        """Return compact deterministic diagnostics keyed by node position."""
        positions = {node: idx for idx, node in enumerate(nodes)}
        return {
            "schema": "generativeqc.tensor.elementwise-fusion.v1",
            "program_identity": self.program_identity,
            "identity": self.identity,
            "fused_groups": len(self.groups),
            "absorbed_nodes": len(self.absorbed),
            "groups": [
                {
                    "root": positions[group.root],
                    "members": [positions[m] for m in group.members],
                    "external_inputs": [
                        positions[inp] for inp in group.external_inputs
                    ],
                    "depth": group.depth,
                }
                for group in sorted(
                    self.groups.values(), key=lambda g: positions[g.root]
                )
            ],
        }


def plan_elementwise_fusion(
    program: Program,
    execution_nodes: Sequence[Node] | None = None,
    *,
    allowed_ops: Collection[str] = FUSIBLE_ELEMENTWISE_OPS,
    max_depth: int = 12,
    max_inputs: int = 12,
    storage_dtype: str = "float64",
) -> ElementwiseFusionPlan:
    """Plan conservative single-consumer elementwise fusion for a TensorIR Program.

    Fusion invariants (fail-closed):
    - Only single-use (``uses[src] == 1``), non-output, non-input producers
      with matching ``spec.dtype == storage_dtype`` and matching
      ``spec.indices`` (or uniform/scalar ``constant``) are absorbed into a
      fusible consumer.
    - No algebraic reassociation occurs: every absorbed node is emitted in
      exact dependency order as a local SSA temporary before its consumer.
    - Register/parameter pressure is bounded by ``max_depth`` and
      ``max_inputs`` (distinct external buffer pointers per fused kernel).
    """
    if not isinstance(program, Program):
        raise TypeError("elementwise fusion requires a TensorIR Program")
    if type(max_depth) is not int or max_depth < 1:
        raise ValueError("max_depth must be a positive integer")
    if type(max_inputs) is not int or max_inputs < 1:
        raise ValueError("max_inputs must be a positive integer")
    allowed = frozenset(allowed_ops)
    nodes = tuple(program.live_nodes if execution_nodes is None else execution_nodes)
    positions = {node: idx for idx, node in enumerate(nodes)}
    outputs = frozenset(program.outputs.values())
    uses: Counter[Node] = Counter(src for node in nodes for src in node.inputs)
    consumers_of: dict[Node, list[Node]] = {}
    for consumer in nodes:
        for src in consumer.inputs:
            consumers_of.setdefault(src, []).append(consumer)

    def _is_fusible_root(node: Node) -> bool:
        return (
            node.op in allowed
            and node.spec.dtype == storage_dtype
            and not node.spec.symmetries
        )

    def _is_broadcast_of_uniform_constant(node: Node) -> bool:
        return (
            node.op == "broadcast"
            and len(node.inputs) == 1
            and _is_uniform_constant(node.inputs[0])
            and not node.inputs[0].spec.symmetries
        )

    # Guard against multi-use constants feeding a chain that terminates in a
    # non-canonical or empty full-reduce (which some backends may leave unfused).
    def _reaches_droppable_reduce(start: Node) -> bool:
        cur = start
        while uses[cur] == 1 and cur not in outputs:
            nxt = consumers_of[cur][0]
            if nxt.op == "reduce":
                return (
                    tuple(nxt.attrs["axes"]) != tuple(range(len(cur.spec.indices)))
                    or cur.spec.size == 0
                )
            if not _is_fusible_root(nxt):
                return False
            cur = nxt
        return False

    def _same_domains(left: tuple[Any, ...], right: tuple[Any, ...]) -> bool:
        return len(left) == len(right) and all(
            a.domain == b.domain for a, b in zip(left, right, strict=True)
        )

    def _is_eligible_constant_broadcast(node: Node) -> bool:
        """Return True when ``node`` is a broadcast of a uniform constant whose
        every consumer is an eligible fusible elementwise root.
        """
        if (
            node in outputs
            or node.spec.dtype != storage_dtype
            or node.spec.symmetries
            or not _is_broadcast_of_uniform_constant(node)
        ):
            return False
        cons = consumers_of.get(node, ())
        return bool(cons) and all(
            _is_fusible_root(c)
            and not _reaches_droppable_reduce(c)
            and c.spec.dtype == storage_dtype
            and _same_domains(node.spec.indices, c.spec.indices)
            for c in cons
        )

    # First identify uniform constants whose every consumer is an eligible
    # constant broadcast. Only these roots can be eliminated cleanly alongside
    # all of their consuming broadcasts with zero external buffer inputs.
    inlinable_broadcast_roots: set[Node] = set()
    for candidate in nodes:
        if (
            candidate in outputs
            or candidate.spec.dtype != storage_dtype
            or candidate.spec.symmetries
            or not _is_uniform_constant(candidate)
        ):
            continue
        cons = consumers_of.get(candidate, ())
        if cons and all(_is_eligible_constant_broadcast(c) for c in cons):
            inlinable_broadcast_roots.add(candidate)

    # Multi-consumer uniform constants and broadcasts of uniform constants
    # whose source constant is itself completely absorbed add zero arithmetic
    # depth and zero external buffer inputs, so EVERY eligible elementwise
    # consumer is guaranteed to absorb them regardless of `max_inputs`.
    inlinable_multi_use_constants: set[Node] = set()
    for candidate in nodes:
        if (
            candidate in outputs
            or uses[candidate] <= 1
            or candidate.spec.dtype != storage_dtype
            or candidate.spec.symmetries
        ):
            continue
        if _is_uniform_constant(candidate):
            cons = consumers_of.get(candidate, ())
            if cons and all(
                _is_fusible_root(c)
                and not _reaches_droppable_reduce(c)
                and c.spec.dtype == storage_dtype
                and (
                    _same_domains(candidate.spec.indices, c.spec.indices)
                    or not candidate.spec.indices
                )
                for c in cons
            ):
                inlinable_multi_use_constants.add(candidate)
        elif (
            _is_eligible_constant_broadcast(candidate)
            and candidate.inputs[0] in inlinable_broadcast_roots
        ):
            inlinable_multi_use_constants.add(candidate)

    def _is_full_reduce_root(node: Node) -> bool:
        """Return True when ``node`` reduces all axes of a dense floating tensor to a scalar."""
        if (
            node.op != "reduce"
            or node.spec.dtype != storage_dtype
            or node.spec.symmetries
        ):
            return False
        if node.spec.indices or len(node.inputs) != 1:
            return False
        src = node.inputs[0]
        if (
            not src.spec.indices
            or src.spec.dtype != storage_dtype
            or src.spec.symmetries
        ):
            return False
        return set(node.attrs["axes"]) == set(range(len(src.spec.indices)))

    def _is_fusible_producer(
        src: Node, target_indices: tuple[Any, ...], target_dtype: str
    ) -> bool:
        if src in outputs or src.op == "input":
            return False
        if uses[src] != 1 and src not in inlinable_multi_use_constants:
            return False
        if src.spec.dtype != target_dtype:
            return False
        if src.spec.symmetries:
            return False
        if _is_uniform_constant(src):
            return (
                _same_domains(src.spec.indices, target_indices) or not src.spec.indices
            )
        if src.op == "broadcast":
            return (
                _same_domains(src.spec.indices, target_indices)
                and len(src.inputs) == 1
                and src.inputs[0].spec.dtype == target_dtype
                and not src.inputs[0].spec.symmetries
            )
        if src.op == "transpose":
            # Absorb single-use innermost-contiguous transposes (axes[-1] == rank - 1),
            # such as (1, 0, 2, 3) antisymmetrizations: consecutive output elements
            # map to consecutive source elements, yielding 100% coalesced GPU loads
            # and unit-stride CPU SIMD inner loops without materializing a scratch buffer.
            axes = tuple(src.attrs["axes"])
            return (
                _same_domains(src.spec.indices, target_indices)
                and len(src.inputs) == 1
                and len(axes) >= 2
                and axes[-1] == len(axes) - 1
                and src.inputs[0].spec.dtype == target_dtype
                and not src.inputs[0].spec.symmetries
            )
        if src.op not in allowed:
            return False
        return _same_domains(src.spec.indices, target_indices)

    def _producer_subgraph(
        src: Node,
    ) -> tuple[tuple[Node, ...], tuple[Node, ...], int, tuple[Node, ...]]:
        """Return ``(members, external_inputs, depth, directly_absorbed_nodes)``."""
        if _is_uniform_constant(src):
            # Immediate literals add zero arithmetic depth or buffer pressure.
            return ((src,), (), 0, (src,))
        if src.op == "broadcast":
            b_src = src.inputs[0]
            # Absorb a uniform constant feeding a broadcast directly into an
            # immediate literal when every consumer of `b_src` absorbs it; keep
            # non-constant inputs external so lower-rank upstream ops are never
            # redundantly recomputed across broadcast axes.
            # Broadcasts are pure index views and add zero arithmetic depth.
            if (
                b_src not in outputs
                and (uses[b_src] == 1 or b_src in inlinable_broadcast_roots)
                and _is_uniform_constant(b_src)
                and not b_src.spec.symmetries
            ):
                return ((b_src, src), (), 0, (b_src, src))
            return ((src,), (b_src,), 0, (src,))
        if src.op == "transpose":
            # Keep the transpose's source materialized so upstream ops are never
            # recomputed across permuted reads; pure index views add zero depth.
            return ((src,), (src.inputs[0],), 0, (src,))
        return (
            node_members.get(src, (src,)),
            node_externals.get(src, ()),
            node_depth.get(src, 1),
            (src,),
        )

    # Bottom-up (dependency-order) chain construction: track each node's
    # candidate fused members, external inputs, and DAG depth so we respect
    # max_depth and max_inputs without exponential backtracking.
    node_members: dict[Node, tuple[Node, ...]] = {}
    node_externals: dict[Node, tuple[Node, ...]] = {}
    node_depth: dict[Node, int] = {}
    absorbed_by_consumer: dict[Node, set[Node]] = {}

    for node in nodes:
        if _is_fusible_root(node):
            target_indices = node.spec.indices
            candidate_absorbed: list[Node] = []
            candidate_members: list[Node] = []
            seen_members: set[Node] = set()
            candidate_externals: list[Node] = []
            seen_externals: set[Node] = set()
            depth = 1

            # Evaluate each input in declaration order; absorb greedily while
            # respecting both max_depth and max_inputs bounds.
            for src in node.inputs:
                if _is_fusible_producer(src, target_indices, node.spec.dtype):
                    sub_members, sub_externals, sub_depth, sub_direct = (
                        _producer_subgraph(src)
                    )
                    merged_depth = max(depth, sub_depth + 1)
                    new_exts = [e for e in sub_externals if e not in seen_externals]
                    if merged_depth <= max_depth and (
                        not new_exts
                        or len(candidate_externals) + len(new_exts) <= max_inputs
                    ):
                        depth = merged_depth
                        for m in sub_members:
                            if m not in seen_members:
                                seen_members.add(m)
                                candidate_members.append(m)
                        for e in new_exts:
                            seen_externals.add(e)
                            candidate_externals.append(e)
                        candidate_absorbed.extend(sub_direct)
                        continue
                if src not in seen_externals:
                    seen_externals.add(src)
                    candidate_externals.append(src)

            candidate_members.append(node)
            node_members[node] = tuple(candidate_members)
            node_externals[node] = tuple(candidate_externals)
            node_depth[node] = depth
            if candidate_absorbed:
                absorbed_by_consumer[node] = set(candidate_absorbed)
        elif _is_full_reduce_root(node):
            # Fuse a single-consumer elementwise producer chain directly into a
            # full-tensor scalar reduction to avoid materializing the O(N) tensor.
            src = node.inputs[0]
            if _is_fusible_producer(src, src.spec.indices, node.spec.dtype):
                sub_members, sub_externals, sub_depth, sub_direct = _producer_subgraph(
                    src
                )
                merged_depth = sub_depth + 1
                if merged_depth <= max_depth and len(sub_externals) <= max_inputs:
                    node_members[node] = (*sub_members, node)
                    node_externals[node] = sub_externals
                    node_depth[node] = merged_depth
                    absorbed_by_consumer[node] = set(sub_direct)

    # Identify all nodes absorbed into their unique consumer.  Only maximal
    # (non-absorbed) consumers with >= 1 absorbed member become FusedElementwiseGroup roots.
    directly_absorbed: set[Node] = set()
    for children in absorbed_by_consumer.values():
        directly_absorbed.update(children)

    groups: dict[Node, FusedElementwiseGroup] = {}
    all_absorbed: set[Node] = set()
    owner_of: dict[Node, Node] = {}

    for node in nodes:
        if node in directly_absorbed:
            continue
        if node not in absorbed_by_consumer:
            continue
        members = node_members[node]
        # Order members strictly by topological position in `nodes`.
        ordered_members = tuple(sorted(members, key=lambda m: positions[m]))
        absorbed = frozenset(m for m in ordered_members if m is not node)
        externals = tuple(sorted(node_externals[node], key=lambda ext: positions[ext]))
        group = FusedElementwiseGroup(
            root=node,
            members=ordered_members,
            absorbed=absorbed,
            external_inputs=externals,
            depth=node_depth[node],
        )
        groups[node] = group
        all_absorbed.update(absorbed)
        for member in absorbed:
            owner_of.setdefault(member, node)

    identity = canonical_hash(
        {
            "schema": "generativeqc.tensor.elementwise-fusion.v1",
            "program_identity": program.logical_hash,
            "groups": [
                {
                    "root": positions[group.root],
                    "members": [positions[m] for m in group.members],
                    "external_inputs": [positions[e] for e in group.external_inputs],
                }
                for group in sorted(groups.values(), key=lambda g: positions[g.root])
            ],
        }
    )
    return ElementwiseFusionPlan(
        program_identity=program.logical_hash,
        groups=MappingProxyType(groups),
        absorbed=frozenset(all_absorbed),
        owner_of=MappingProxyType(owner_of),
        identity=identity,
    )
