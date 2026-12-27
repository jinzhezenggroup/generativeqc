"""Generalized runtime-shape AOT C++ and CUDA/cuBLAS lowering for TensorIR.

This module bridges audited TensorIR Programs (and compiler-derived JVP/VJP
programs from :mod:`generativeqc_compiler.tensor.ad_program`) to build-time
AOT C++ (host BLAS) and CUDA (cuBLAS) evaluators with arbitrary runtime
extents.

Design invariants:
- Reuses existing TensorIR passes (:func:`prepare_for_backend`,
  :func:`gemm_contract`, :func:`plan_symbolic_arena`, and
  :func:`emit_scaled_bilinear`); introduces no second mathematical IR or
  differentiation engine.
- Emits checked runtime arena capacity queries (``*_arena_elements``) and
  exact scalar contraction work counts (``*_contraction_work``). No hidden
  dynamic allocations, runtime JIT compilation, or Python orchestration appear
  in generated native code.
- Binary contractions matching :func:`gemm_contract` lower to transpose-aware
  row-major GEMM / batched GEMM callbacks on CPU and ``cublasDgemm`` /
  ``cublasDgemmStridedBatched`` on CUDA, avoiding O(N^3) scalar loops.
- Contiguous ``slice`` and its reverse-mode adjoint ``scatter_add`` lower with
  symbolic runtime offsets so block-partitioned spaces (such as orbital +
  virtual + CABS extended RI frames) differentiate cleanly at runtime shapes.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from string import ascii_letters
from typing import TYPE_CHECKING

from .cuda_gemm import GemmContract, gemm_contract
from .fusion import (
    ElementwiseFusionPlan,
    FusedElementwiseGroup,
    plan_elementwise_fusion,
)
from .gemm_lowering import match_direct_gemm
from .ir import Node, _infer, einsum, transpose
from .native_arena import SymbolicArenaPlan, plan_symbolic_arena
from .optimize import prepare_for_backend, rewrite
from .precision import precision_execution_contracts, remap_precision_execution
from .program import Program, hash_node
from .rational_power import emit_rational_power_statements
from .scaled_arithmetic import emit_scaled_bilinear
from .transpose_lowering import coalesce_symbolic_transpose
from .types import spec_to_payload

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence

    from .types import Index, TensorSpec

_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z_0-9]*$")


def _check_ident(name: str, label: str) -> str:
    if not isinstance(name, str) or _IDENT_RE.fullmatch(name) is None:
        raise ValueError(f"{label} must be a valid C++ identifier, got {name!r}")
    return name


def _fraction_hex(pair: tuple[int, int]) -> str:
    value = float(Fraction(*pair))
    if not math.isfinite(value):
        raise ValueError(f"non-finite rational literal: {pair}")
    return value.hex()


@dataclass(frozen=True)
class SpacePartition:
    """Symbolic partition of a representative TensorIR IndexSpace.

    ``boundaries`` maps representative integer coordinates (including ``0``
    and the full representative size) to C++ ``std::size_t`` offset expressions
    (for example ``{0: "0", 2: "occ", 5: "obs", 9: "ri"}``).
    ``extents`` maps representative ``(start, stop)`` slice bounds to C++
    ``std::size_t`` extent expressions (for example ``{(0, 2): "occ",
    (2, 5): "vir", (0, 5): "obs", (5, 9): "cabs", (0, 9): "ri"}``).
    """

    boundaries: Mapping[int, str]
    extents: Mapping[tuple[int, int], str]

    def resolve_extent(self, start: int, stop: int) -> str:
        key = (start, stop)
        if key in self.extents:
            return self.extents[key]
        if start == stop:
            return "0"
        if start in self.boundaries and stop in self.boundaries:
            lo, hi = self.boundaries[start], self.boundaries[stop]
            return hi if lo == "0" else f"(({hi}) - ({lo}))"
        raise ValueError(f"unmapped symbolic slice bounds ({start}, {stop})")

    def resolve_offset(self, start: int) -> str:
        if start in self.boundaries:
            return self.boundaries[start]
        raise ValueError(f"unmapped symbolic slice start offset {start}")


def _emit_runtime_check_stmts(
    checks: Iterable[tuple[str, str]], *, indent: str = "  "
) -> list[str]:
    """Emit C++ ``std::invalid_argument`` guards for declarative dimension checks."""
    stmts: list[str] = []
    for cond, msg in checks:
        encoded = json.dumps(msg, ensure_ascii=True)
        stmts.append(f"{indent}if (!({cond})) throw std::invalid_argument({encoded});")
    return stmts


@dataclass(frozen=True)
class RuntimeShapeSpec:
    """Symbolic runtime-dimension contract for one AOT program family.

    ``dimensions`` are the explicit ``std::size_t`` parameters passed to every
    generated function. ``derived`` are ``(name, cpp_expr)`` pairs computed
    once on the host (e.g. ``obs = checked_add(occ, vir)``). ``runtime_checks``
    are ``(cpp_bool_expr, error_message)`` preconditions validated before any
    derived extent computation, arena query, or buffer access.
    """

    dimensions: tuple[str, ...]
    dimension_for_index: Callable[[Index], str]
    derived: tuple[tuple[str, str], ...] = ()
    offset_for_slice: Callable[[Index, int, int], str] | None = None
    runtime_checks: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        if not self.dimensions or len(set(self.dimensions)) != len(self.dimensions):
            raise ValueError("dimensions must be a non-empty tuple of unique names")
        for dim in self.dimensions:
            _check_ident(dim, "dimension name")
        seen = set(self.dimensions)
        for name, _ in self.derived:
            _check_ident(name, "derived dimension name")
            if name in seen:
                raise ValueError(f"duplicate derived dimension name {name!r}")
            seen.add(name)

    @property
    def all_dim_names(self) -> tuple[str, ...]:
        return (*self.dimensions, *(name for name, _ in self.derived))

    def dim_params(self) -> str:
        return ", ".join(f"std::size_t {d}" for d in self.dimensions)

    def all_dim_params(self) -> str:
        return ", ".join(f"std::size_t {d}" for d in self.all_dim_names)

    def all_dim_args(self) -> str:
        return ", ".join(self.all_dim_names)

    def runtime_check_stmts(self) -> list[str]:
        return _emit_runtime_check_stmts(self.runtime_checks)

    def derived_decls(self) -> list[str]:
        return [
            f"  [[maybe_unused]] const std::size_t {name} = {expr};"
            for name, expr in self.derived
        ]

    @classmethod
    def from_spaces(
        cls,
        dimensions: tuple[str, ...],
        *,
        derived: tuple[tuple[str, str], ...] = (),
        simple_spaces: Mapping[str, str] | None = None,
        partitions: Mapping[str, SpacePartition] | None = None,
        kind_fallback: Mapping[str, str] | None = None,
        runtime_checks: tuple[tuple[str, str], ...] = (),
    ) -> RuntimeShapeSpec:
        """Construct a declarative shape mapping from named spaces and partitions."""
        simple = dict(simple_spaces or {})
        parts = dict(partitions or {})
        kinds = dict(kind_fallback or {})

        def dim_of(index: Index) -> str:
            if index.selection is not None:
                raise ValueError(
                    f"selected axis {index} is not supported by symbolic runtime-shape mapping"
                )
            space_name = index.space.name
            if space_name in parts:
                stop = index.space.size if index.stop is None else index.stop
                return parts[space_name].resolve_extent(index.start, stop)
            if space_name in simple:
                if index.start != 0 or index.stop != index.space.size:
                    raise ValueError(
                        f"unexpected partial slice {index} on simple space {space_name!r}"
                    )
                return simple[space_name]
            if index.space.kind in kinds:
                if index.start != 0 or index.stop != index.space.size:
                    raise ValueError(
                        f"unexpected partial slice {index} on kind {index.space.kind!r}"
                    )
                return kinds[index.space.kind]
            raise ValueError(
                f"no symbolic runtime dimension registered for index {index}"
            )

        def offset_of(parent: Index, start: int, stop: int) -> str:
            del stop
            if parent.selection is not None:
                raise ValueError(
                    f"selected parent axis {parent} is not supported by symbolic slice offset"
                )
            space_name = parent.space.name
            if space_name in parts:
                part = parts[space_name]
                absolute = part.resolve_offset(parent.start + start)
                base = part.resolve_offset(parent.start)
                return absolute if base == "0" else f"(({absolute}) - ({base}))"
            if start == 0:
                return "0"
            raise ValueError(
                f"no symbolic slice offset registered for {parent} start={start}"
            )

        return cls(
            dimensions=dimensions,
            derived=derived,
            dimension_for_index=dim_of,
            offset_for_slice=offset_of,
            runtime_checks=runtime_checks,
        )


def _matrix_operand(
    value: Node,
    labels: tuple[int, ...],
    batch: tuple[int, ...],
    rows: tuple[int, ...],
    columns: tuple[int, ...],
) -> tuple[Node, tuple[int, ...]]:
    """Fold existing transposes into labels before deciding whether to pack."""
    while value.op == "transpose":
        axes = value.attrs["axes"]
        labels = tuple(labels[axes.index(axis)] for axis in range(len(axes)))
        value = value.inputs[0]
    order = batch + rows + columns
    if labels in (order, batch + columns + rows):
        return value, labels
    axes = tuple(labels.index(label) for label in order)
    return transpose(value, axes), order


def pack_gemm_contractions(program: Program, *, allow_batch: bool = True) -> Program:
    """Rewrite binary einsums into transpose-aware GEMM/batched-GEMM layouts.

    Preserves exact contraction semantics and reduction order; only inserts
    minimal transposes when an operand or output is not already grouped as
    ``(batch, M, K)`` / ``(batch, K, M)`` etc. Non-GEMM einsums (traces,
    inner products, diagonals, multi-operand contractions) stay unchanged.
    """
    mapped: dict[Node, Node] = {}
    for node in program.dependency_order:
        inputs = tuple(mapped[x] for x in node.inputs)
        current = (
            node
            if inputs == node.inputs
            else Node(
                node.op,
                inputs,
                _infer(node.op, inputs, node.attrs, node.spec),
                node.attributes,
            )
        )
        contract = gemm_contract(current)
        if (
            contract is None
            or (contract.batch_labels and not allow_batch)
            or not (contract.m_labels or contract.n_labels)
            or not contract.k_labels
        ):
            mapped[node] = current
            continue
        # Fast path: if operands and output already form a direct or swapped
        # permuted-group GEMM and neither operand is a foldable transpose,
        # keep the contraction with zero extra transposes.
        direct = (
            match_direct_gemm(contract, ignore_singletons=False, allow_swap=True)
            if all(inp.op != "transpose" for inp in current.inputs)
            else None
        )
        if direct is not None:
            if not direct.swapped:
                mapped[node] = current
                continue
            used = sorted(
                {*contract.a_labels, *contract.b_labels, *contract.output_labels}
            )
            if len(used) <= len(ascii_letters):
                letters = {label: ascii_letters[i] for i, label in enumerate(used)}
                eq = (
                    f"{''.join(letters[i] for i in contract.b_labels)},"
                    f"{''.join(letters[i] for i in contract.a_labels)}"
                    f"->{''.join(letters[i] for i in contract.output_labels)}"
                )
                mapped[node] = einsum(
                    eq,
                    current.inputs[1],
                    current.inputs[0],
                    coefficient=Fraction(*current.attrs["coefficient"]),
                )
                continue
        # When the target output order is (batch, n, m) rather than
        # (batch, m, n), swap the two operands so the GEMM writes directly into
        # (batch, n, m) with zero post-GEMM output transpose.  Because scalar
        # multiplication is commutative and k_labels order is preserved, this
        # rewrite is bit-exact.
        swap_operands = (
            bool(contract.m_labels)
            and bool(contract.n_labels)
            and contract.output_labels
            == contract.batch_labels + contract.n_labels + contract.m_labels
        )
        if swap_operands:
            left, a_labels = _matrix_operand(
                current.inputs[1],
                contract.b_labels,
                contract.batch_labels,
                contract.n_labels,
                contract.k_labels,
            )
            right, b_labels = _matrix_operand(
                current.inputs[0],
                contract.a_labels,
                contract.batch_labels,
                contract.k_labels,
                contract.m_labels,
            )
            out_order = contract.output_labels
        else:
            left, a_labels = _matrix_operand(
                current.inputs[0],
                contract.a_labels,
                contract.batch_labels,
                contract.m_labels,
                contract.k_labels,
            )
            right, b_labels = _matrix_operand(
                current.inputs[1],
                contract.b_labels,
                contract.batch_labels,
                contract.k_labels,
                contract.n_labels,
            )
            out_order = contract.c_order
        used = sorted({*a_labels, *b_labels, *out_order})
        if len(used) > len(ascii_letters):
            mapped[node] = current
            continue
        letters = {label: ascii_letters[i] for i, label in enumerate(used)}
        eq = (
            f"{''.join(letters[i] for i in a_labels)},"
            f"{''.join(letters[i] for i in b_labels)}"
            f"->{''.join(letters[i] for i in out_order)}"
        )
        product = einsum(
            eq, left, right, coefficient=Fraction(*current.attrs["coefficient"])
        )
        if out_order != contract.output_labels:
            out_axes = tuple(out_order.index(label) for label in contract.output_labels)
            product = transpose(product, out_axes)
        mapped[node] = product
    return Program(
        {name: mapped[out] for name, out in program.outputs.items()},
        provenance={**program.provenance, "gemm_packed": True},
    )


def _same_post_pack_node(left: Node, right: Node) -> bool:
    """Exact semantic equivalence guard for post-pack value numbering."""
    return (
        left.op == right.op
        and spec_to_payload(left.spec, logical=True)
        == spec_to_payload(right.spec, logical=True)
        and left.attributes == right.attributes
        and len(left.inputs) == len(right.inputs)
        and all(a is b for a, b in zip(left.inputs, right.inputs, strict=True))
    )


def _peak_safe_post_pack_cse(program: Program) -> Program:
    """Deduplicate post-packing nodes without inflating symbolic peak arena memory.

    Unbounded CSE on high-rank (rank >= 3) operand-packing transposes can extend
    a transposed buffer's live range across hundreds of intervening operations
    and increase peak arena memory on large VJP/Lambda graphs.  This pass:

    1. Collapses view chains (``transpose(transpose(...))`` and identity
       transposes) unconditionally.
    2. Computes the fusion-aware per-symbolic-shape live-count curve and peak
       along ``program.dependency_order``.
    3. Deduplicates non-transpose nodes (including duplicate GEMMs) and
       low-rank (rank <= 2) transposes unconditionally.
    4. Deduplicates identical high-rank (rank >= 3) transposes only when
       extending the earlier representative's live range across the intervening
       gap stays within the existing symbolic peak live count for that shape.
    """
    cur = rewrite(rewrite(program, "view_canonicalization"), "identity_transposes")
    nodes = cur.dependency_order
    if not nodes:
        return cur
    contracts = precision_execution_contracts(cur)
    pos = {node: idx for idx, node in enumerate(nodes)}
    outputs = frozenset(cur.outputs.values())
    n_nodes = len(nodes)
    fusion = plan_elementwise_fusion(cur, nodes)
    absorbed = fusion.absorbed

    def _shape_key(node: Node) -> tuple[tuple[str, int, bool, int], ...]:
        return tuple(
            sorted(
                (
                    idx.space.name,
                    idx.start,
                    idx.stop is None,
                    0 if idx.stop is None else idx.stop,
                )
                for idx in node.spec.indices
            )
        )

    # Expand effective reads through absorbed elementwise nodes identically to
    # plan_symbolic_arena so live curves reflect true materialized arena slots.
    expanded_reads: dict[Node, tuple[Node, ...]] = {}
    for node in nodes:
        reads: list[Node] = []
        seen_reads: set[Node] = set()
        for src in node.inputs:
            if src in absorbed:
                for transitive in expanded_reads[src]:
                    if transitive not in seen_reads:
                        seen_reads.add(transitive)
                        reads.append(transitive)
            elif src not in seen_reads:
                seen_reads.add(src)
                reads.append(src)
        expanded_reads[node] = tuple(reads)

    last_use: dict[Node, int] = {node: pos[node] for node in nodes}
    for idx, node in enumerate(nodes):
        if node in absorbed:
            continue
        for src in expanded_reads[node]:
            last_use[src] = max(last_use[src], idx)
    for out in outputs:
        last_use[out] = n_nodes - 1

    live_curves: dict[tuple[tuple[str, int, bool, int], ...], list[int]] = {}
    for node in nodes:
        if node.op == "input" or node in absorbed:
            continue
        sk = _shape_key(node)
        curve = live_curves.get(sk)
        if curve is None:
            curve = [0] * n_nodes
            live_curves[sk] = curve
        start, stop = pos[node], last_use[node]
        for step in range(start, stop + 1):
            curve[step] += 1
    peaks = {sk: (max(curve) if curve else 0) for sk, curve in live_curves.items()}

    def _extend_live_curve(
        sk: tuple[tuple[str, int, bool, int], ...],
        rep_last: int,
        curr_def: int,
        curr_last: int,
    ) -> None:
        curve = live_curves.get(sk)
        if curve is None:
            return
        for step in range(rep_last + 1, curr_def):
            curve[step] += 1
        overlap_end = min(rep_last, curr_last)
        for step in range(curr_def, overlap_end + 1):
            curve[step] -= 1

    replacements: dict[Node, Node] = {}
    hashes: dict[Node, str] = {}
    by_digest: dict[tuple[str, object], list[tuple[Node, int]]] = defaultdict(list)
    trans_reps: dict[tuple[str, object], list[tuple[Node, int]]] = defaultdict(list)
    changed = False

    for idx, node in enumerate(nodes):
        new_inputs = tuple(replacements[src] for src in node.inputs)
        updated = node
        if new_inputs != node.inputs:
            updated = Node(
                node.op,
                new_inputs,
                _infer(node.op, new_inputs, node.attrs, node.spec),
                node.attributes,
            )
            changed = True
        digest = hash_node(updated, hashes)
        bucket_key = (digest, contracts.get(node))
        # Keep single-consumer elementwise nodes absorbed by fusion untouched:
        # deduplicating two absorbed producers raises use count to >=2, breaking
        # elementwise fusion and materializing a new arena buffer.
        if node in absorbed:
            hashes[updated] = digest
            replacements[node] = updated
        elif updated.op == "transpose" and len(updated.spec.indices) >= 3:
            sk = _shape_key(updated)
            curve = live_curves.get(sk)
            peak = peaks.get(sk, 0)
            curr_last = last_use[node]
            chosen: Node | None = None
            reps = trans_reps[bucket_key]
            # Prefer the most recent semantically identical representative to
            # minimize live-range extension.
            for r_idx in range(len(reps) - 1, -1, -1):
                rep, rep_last = reps[r_idx]
                if not _same_post_pack_node(rep, updated):
                    continue
                gap_start = rep_last + 1
                gap_end = idx
                if (
                    curve is None
                    or gap_start >= gap_end
                    or all(
                        curve[step] + 1 <= peak for step in range(gap_start, gap_end)
                    )
                ):
                    _extend_live_curve(sk, rep_last, idx, curr_last)
                    reps[r_idx] = (rep, max(rep_last, curr_last))
                    chosen = rep
                    break
            if chosen is not None:
                replacements[node] = chosen
                changed = True
            else:
                hashes[updated] = digest
                reps.append((updated, curr_last))
                replacements[node] = updated
        else:
            curr_last = last_use[node]
            reps = by_digest[bucket_key]
            chosen_idx = next(
                (
                    r_idx
                    for r_idx, (cand, _) in enumerate(reps)
                    if _same_post_pack_node(cand, updated)
                ),
                None,
            )
            if chosen_idx is not None:
                rep, rep_last = reps[chosen_idx]
                if updated.op != "input":
                    _extend_live_curve(_shape_key(updated), rep_last, idx, curr_last)
                reps[chosen_idx] = (rep, max(rep_last, curr_last))
                replacements[node] = rep
                changed = True
            else:
                hashes[updated] = digest
                reps.append((updated, curr_last))
                replacements[node] = updated

    if not changed:
        return rewrite(cur, "dead_nodes")
    rebuilt_outputs = {name: replacements[out] for name, out in cur.outputs.items()}
    rebuilt = Program(
        rebuilt_outputs,
        provenance=remap_precision_execution(cur, replacements, rebuilt_outputs, ()),
    )
    return rewrite(rebuilt, "dead_nodes")


def prepare_runtime_program(
    program: Program,
    *,
    backend: str = "cpu",
    pack_gemm: bool = True,
    allow_batch_gemm: bool = True,
    preserve_reduction_order: bool = True,
) -> Program:
    """Optimize and GEMM-pack a TensorIR Program for runtime-shape AOT emission."""
    prepared = prepare_for_backend(
        program, backend, preserve_reduction_order=preserve_reduction_order
    )
    if pack_gemm:
        packed = pack_gemm_contractions(prepared, allow_batch=allow_batch_gemm)
        # Deduplicate identical operand-packing transposes (guarded so high-rank
        # live ranges never raise symbolic peak arena memory) and collapse
        # chained transposes across GEMM boundaries.  These exact passes
        # preserve every packed GEMM layout and reduction order bit-for-bit.
        packed = _peak_safe_post_pack_cse(packed)
        prepared = Program(
            packed.outputs,
            provenance={**prepared.provenance, **packed.provenance},
        )
    return Program(
        prepared.outputs,
        provenance={
            **prepared.provenance,
            "native_execution_order": "dependencies",
        },
    )


@dataclass(frozen=True)
class _PackedGemmRecipe:
    a_trans: bool
    b_trans: bool
    batch_expr: str
    m_expr: str
    n_expr: str
    k_expr: str
    batched: bool
    alpha_hex: str
    swapped: bool = False


def _label_dims(node: Node, shape_spec: RuntimeShapeSpec) -> dict[int, str]:
    dims: dict[int, str] = {}
    for operand, op_labels in zip(node.inputs, node.attrs["labels"], strict=True):
        for label, index in zip(op_labels, operand.spec.indices, strict=True):
            dim = shape_spec.dimension_for_index(index)
            if label in dims and dims[label] != dim:
                raise ValueError(
                    f"conflicting symbolic dims for einsum label {label}: {dims[label]} vs {dim}"
                )
            dims[label] = dim
    return dims


def _prod_expr(factors: Iterable[str], *, checked: bool) -> str:
    items = [f for f in factors if f != "1"]
    if not items:
        return "1"
    if len(items) == 1:
        return items[0]
    if checked:
        return "checked_product({" + ", ".join(items) + "})"
    return "(" + " * ".join(items) + ")"


def _spec_size(
    spec: TensorSpec, shape_spec: RuntimeShapeSpec, *, checked: bool = True
) -> str:
    if not spec.indices:
        return "1"
    return _prod_expr(
        (shape_spec.dimension_for_index(i) for i in spec.indices), checked=checked
    )


def _packed_gemm_recipe(
    node: Node, shape_spec: RuntimeShapeSpec
) -> _PackedGemmRecipe | None:
    contract: GemmContract | None = gemm_contract(node)
    if contract is None or not contract.k_labels:
        return None
    direct = match_direct_gemm(contract, ignore_singletons=False, allow_swap=True)
    if direct is None:
        return None
    dims = _label_dims(node, shape_spec)
    return _PackedGemmRecipe(
        a_trans=direct.left_trans,
        b_trans=direct.right_trans,
        batch_expr=_prod_expr((dims[i] for i in direct.batch_order), checked=True),
        m_expr=_prod_expr((dims[i] for i in direct.left_rows), checked=True),
        n_expr=_prod_expr((dims[i] for i in direct.right_cols), checked=True),
        k_expr=_prod_expr((dims[i] for i in direct.k_order), checked=True),
        batched=bool(direct.batch_order),
        alpha_hex=_fraction_hex(node.attrs["coefficient"]),
        swapped=direct.swapped,
    )


def _classify_constant(node: Node) -> tuple[str, float]:
    """Classify a TensorIR constant for dynamic-shape emission.

    Returns ``("scalar", val)``, ``("uniform", val)``, or ``("identity", 1.0)``.
    Explicit ``structure="identity"`` metadata from the IR producer takes
    precedence so 1x1 representative identities still expand diagonally at
    larger runtime dimensions without misclassifying genuine 1x1 uniform
    constants.
    """
    raw = node.attrs["values"]
    if not node.spec.indices:
        val = float(Fraction(*raw[0]))
        if not math.isfinite(val):
            raise ValueError("non-finite scalar constant")
        return ("scalar", val)
    floats = [float(Fraction(*pair)) for pair in raw]
    if any(not math.isfinite(v) for v in floats):
        raise ValueError("non-finite tensor constant")
    if node.attrs.get("structure") == "identity":
        return ("identity", 1.0)
    first = floats[0]
    if all(v == first for v in floats):
        return ("uniform", first)
    if len(node.spec.shape) == 2 and node.spec.shape[0] == node.spec.shape[1]:
        n = node.spec.shape[0]
        if all(
            floats[i * n + j] == (1.0 if i == j else 0.0)
            for i in range(n)
            for j in range(n)
        ):
            return ("identity", 1.0)
    raise ValueError(
        f"unsupported non-uniform constant tensor of shape {node.spec.shape} for runtime-shape AOT"
    )


def _contiguous_scatter_start(node: Node) -> int | None:
    positions = node.attrs["positions"]
    if not positions:
        return 0
    start = positions[0]
    if all(pos == start + i for i, pos in enumerate(positions)):
        return start
    return None


def _flat_coords_expr(
    coords: list[str], spec: TensorSpec, shape_spec: RuntimeShapeSpec
) -> str:
    if not coords:
        return "0"
    expr = coords[0]
    for coord, index in zip(coords[1:], spec.indices[1:], strict=True):
        dim = shape_spec.dimension_for_index(index)
        expr = f"(({expr}) * ({dim}) + ({coord}))"
    return expr


def _coalesce_symbolic_transpose(
    out_dims: Sequence[str], axes: Sequence[int]
) -> tuple[list[str], list[int]]:
    """Merge maximal contiguous axis runs in a symbolic transpose permutation.

    Delegates to :func:`coalesce_symbolic_transpose` so all symbolic backends
    share one canonical contiguous-run coalescer while retaining checked
    runtime dimension products.
    """
    return coalesce_symbolic_transpose(
        out_dims, axes, combine=lambda dims: _prod_expr(dims, checked=True)
    )


def _flat_dims_coords_expr(coords: Sequence[str], dims: Sequence[str]) -> str:
    """Emit Horner row-major flat offset from explicit symbolic dimension expressions."""
    if not coords:
        return "0"
    expr = coords[0]
    for dim, coord in zip(dims[1:], coords[1:], strict=True):
        expr = f"(({expr}) * ({dim}) + ({coord}))"
    return expr


def _execution_nodes(program: Program) -> tuple[Node, ...]:
    if program.provenance.get("native_execution_order") == "dependencies":
        return program.dependency_order
    return program.live_nodes


def _ordered_inputs(program: Program) -> tuple[str, ...]:
    return tuple(
        sorted(node.attrs["name"] for node in program.live_nodes if node.op == "input")
    )


def _input_field_decls(program: Program) -> tuple[str, ...]:
    """Emit typed C++ input struct pointer fields (float64 or int64 controls)."""
    input_nodes = {n.attrs["name"]: n for n in program.live_nodes if n.op == "input"}
    decls: list[str] = []
    for name in _ordered_inputs(program):
        ctype = (
            "const std::int64_t*"
            if input_nodes[name].spec.dtype == "int64"
            else "const double*"
        )
        decls.append(f"  {ctype} {name}{{}};")
    return tuple(decls)


@dataclass(frozen=True)
class _GroupedGemmRecipe:
    """Matrix-multiply shape recipe for GEMM-shaped ``grouped_einsum`` nodes."""

    a_trans: bool
    b_trans: bool
    m_expr: str
    k_expr: str
    n_expr: str
    alpha_hex: str


def _grouped_gemm_recipe(
    node: Node, shape_spec: RuntimeShapeSpec
) -> _GroupedGemmRecipe | None:
    """Match 2D matrix-multiply ``grouped_einsum`` patterns across all 4 transposes.

    Recognizes ``mk,kn->mn``, ``mk,nk->mn``, ``km,kn->mn``, and ``km,nk->mn``
    (with arbitrary label names) so CPU can dispatch to ``HostGemmFn`` / OpenMP
    and CUDA can launch a bank-conflict-free 16x16 shared-memory tiled kernel.
    """
    if node.op != "grouped_einsum" or len(node.inputs) != 3:
        return None
    output = tuple(node.attrs["output"])
    if len(output) != 2 or output[0] == output[1]:
        return None
    m_lbl, n_lbl = output
    dims = _grouped_label_dims(node, shape_spec)
    reduced = [lbl for lbl in sorted(dims) if lbl not in output]
    if len(reduced) != 1:
        return None
    k_lbl = reduced[0]
    lhs_labels = tuple(node.attrs["labels"][0])
    rhs_labels = tuple(node.attrs["labels"][1])
    if lhs_labels == (m_lbl, k_lbl):
        a_trans = False
    elif lhs_labels == (k_lbl, m_lbl):
        a_trans = True
    else:
        return None
    if rhs_labels == (k_lbl, n_lbl):
        b_trans = False
    elif rhs_labels == (n_lbl, k_lbl):
        b_trans = True
    else:
        return None
    return _GroupedGemmRecipe(
        a_trans=a_trans,
        b_trans=b_trans,
        m_expr=dims[m_lbl],
        k_expr=dims[k_lbl],
        n_expr=dims[n_lbl],
        alpha_hex=_fraction_hex(node.attrs["coefficient"]),
    )


def _product_expr(dims: list[str]) -> str:
    if not dims:
        return "std::size_t{1}"
    if len(dims) == 1:
        return f"({dims[0]})"
    return "checked_product({" + ", ".join(dims) + "})"


def _grouped_label_dims(node: Node, shape_spec: RuntimeShapeSpec) -> dict[int, str]:
    lhs, rhs, _ = node.inputs
    labels = node.attrs["labels"]
    dims: dict[int, str] = {}
    for operand, op_labels in ((lhs, labels[0]), (rhs, labels[1])):
        for lbl, idx in zip(op_labels, operand.spec.indices[1:], strict=True):
            dims.setdefault(lbl, shape_spec.dimension_for_index(idx))
    return dims


def _is_finite_fraction(value: Fraction) -> bool:
    """Return True iff *value* converts to a finite IEEE-754 float64 without overflow."""
    try:
        return math.isfinite(float(value))
    except OverflowError:
        return False


@dataclass(frozen=True)
class _GemmAccumOverride:
    """In-place GEMM accumulation parameters when a direct GEMM feeds an ``add``."""

    alpha_hex: str
    beta_hex: str


@dataclass(frozen=True)
class _ResidualAddPlan:
    """Remaining non-GEMM terms added in-place onto an accumulated ``add`` slot."""

    terms: tuple[tuple[Node, tuple[int, int]], ...]


@dataclass(frozen=True)
class _PreparedProgramPlan:
    """Ordered execution nodes, elementwise fusion, view/GEMM-accum aliases, and arena."""

    nodes: tuple[Node, ...]
    fusion: ElementwiseFusionPlan | None
    arena: SymbolicArenaPlan
    view_aliases: Mapping[Node, Node]
    gemm_overrides: Mapping[Node, _GemmAccumOverride]
    residual_adds: Mapping[Node, _ResidualAddPlan]


def _plan_runtime_program(
    program: Program,
    shape_spec: RuntimeShapeSpec,
    *,
    fuse_elementwise: bool = True,
    cross_size_reuse: bool = True,
) -> _PreparedProgramPlan:
    """Plan execution order, elementwise fusion, view/GEMM-add aliasing, and arena."""
    nodes = _execution_nodes(program)
    fusion = plan_elementwise_fusion(program, nodes) if fuse_elementwise else None
    fusion_absorbed = frozenset() if fusion is None else fusion.absorbed
    fusion_groups = {} if fusion is None else fusion.groups
    outputs_set = frozenset(program.outputs.values())
    pos = {node: idx for idx, node in enumerate(nodes)}
    uses: Counter[Node] = Counter(src for node in nodes for src in node.inputs)

    # Phase 1: Zero-copy view aliasing for FP64 reshape and stop_gradient nodes.
    # Reshape still emits its runtime element-count check; both skip copies and
    # share their canonical root's buffer/slot without allocating arena space.
    view_aliases: dict[Node, Node] = {}
    for node in nodes:
        if node in fusion_absorbed or node in fusion_groups:
            continue
        if node.op in ("reshape", "stop_gradient") and node.spec.dtype == "float64":
            src = node.inputs[0]
            if src.spec.dtype == "float64":
                root = view_aliases.get(src, src)
                if root not in fusion_absorbed:
                    view_aliases[node] = root
    view_alias_targets = frozenset(view_aliases.values())

    # Phase 2: Universal beta != 0 in-place GEMM-add accumulation.
    # Direct/swapped single-use GEMMs feeding an unfused add write directly into
    # the add's destination slot (or an in-place mutable seed chain's slot) with
    # beta = 0 / beta = c_seed / beta = 1, eliminating GEMM scratch buffers and
    # redundant add passes across CPU BLAS and CUDA cuBLAS.
    slot_aliases: dict[Node, Node] = dict(view_aliases)
    gemm_overrides: dict[Node, _GemmAccumOverride] = {}
    residual_adds: dict[Node, _ResidualAddPlan] = {}
    chain_root: dict[Node, Node] = {}
    mutated_seeds: set[Node] = set()

    for node in nodes:
        if node.op != "add" or node in fusion_absorbed or node.spec.dtype != "float64":
            continue
        in_fused_root = node in fusion_groups
        gemm_terms: list[tuple[Node, Fraction]] = []
        other_terms: list[tuple[Node, tuple[int, int]]] = []
        for src, coeff in zip(node.inputs, node.attrs["coefficients"], strict=True):
            if (
                src.op == "einsum"
                and len(src.inputs) == 2
                and uses[src] == 1
                and src not in outputs_set
                and src not in fusion_absorbed
                and src not in fusion_groups
                and src not in view_aliases
                and src not in view_alias_targets
                and _packed_gemm_recipe(src, shape_spec) is not None
            ):
                combined_alpha = Fraction(*src.attrs["coefficient"]) * Fraction(*coeff)
                if _is_finite_fraction(combined_alpha):
                    gemm_terms.append((src, combined_alpha))
                    continue
            other_terms.append((src, coeff))
        if not gemm_terms:
            continue
        gemm_terms.sort(key=lambda item: pos[item[0]])

        if not in_fused_root and not other_terms:
            for k, (g, alpha_frac) in enumerate(gemm_terms):
                slot_aliases[g] = node
                beta_pair = (0, 1) if k == 0 else (1, 1)
                gemm_overrides[g] = _GemmAccumOverride(
                    _fraction_hex((alpha_frac.numerator, alpha_frac.denominator)),
                    _fraction_hex(beta_pair),
                )
            residual_adds[node] = _ResidualAddPlan(terms=())
            continue

        if (
            not in_fused_root
            and len(other_terms) == 1
            and node not in view_alias_targets
        ):
            seed, c_seed = other_terms[0]
            beta_seed = Fraction(*c_seed)
            seed_root = chain_root.get(seed, seed)
            if (
                _is_finite_fraction(beta_seed)
                and uses[seed] == 1
                and seed not in outputs_set
                and seed.op != "input"
                and seed not in fusion_absorbed
                and seed not in view_aliases
                and seed not in view_alias_targets
                and seed not in mutated_seeds
                and seed_root not in slot_aliases
                and seed_root.op != "input"
                and seed_root not in view_alias_targets
                and all(pos[g] > pos[seed] for g, _ in gemm_terms)
            ):
                mutated_seeds.add(seed)
                slot_aliases[node] = seed_root
                chain_root[node] = seed_root
                for k, (g, alpha_frac) in enumerate(gemm_terms):
                    slot_aliases[g] = seed_root
                    beta_pair = (
                        (beta_seed.numerator, beta_seed.denominator)
                        if k == 0
                        else (1, 1)
                    )
                    gemm_overrides[g] = _GemmAccumOverride(
                        _fraction_hex((alpha_frac.numerator, alpha_frac.denominator)),
                        _fraction_hex(beta_pair),
                    )
                residual_adds[node] = _ResidualAddPlan(terms=())
                continue

        for k, (g, alpha_frac) in enumerate(gemm_terms):
            slot_aliases[g] = node
            beta_pair = (0, 1) if k == 0 else (1, 1)
            gemm_overrides[g] = _GemmAccumOverride(
                _fraction_hex((alpha_frac.numerator, alpha_frac.denominator)),
                _fraction_hex(beta_pair),
            )
        residual_adds[node] = _ResidualAddPlan(terms=tuple(other_terms))

    arena = plan_symbolic_arena(
        program,
        dimension_symbol=shape_spec.dimension_for_index,
        execution_nodes=nodes,
        absorbed_nodes=() if fusion is None else fusion.absorbed,
        slot_aliases=slot_aliases,
        cross_size_reuse=cross_size_reuse,
    )
    return _PreparedProgramPlan(
        nodes=nodes,
        fusion=fusion,
        arena=arena,
        view_aliases=view_aliases,
        gemm_overrides=gemm_overrides,
        residual_adds=residual_adds,
    )


def _lower_aot_power(
    var: str, exponent: tuple[int, int], *, cuda: bool, prefix: str
) -> tuple[list[str], str]:
    """Lower ``var ** exponent`` for positive finite ``var`` via shared rational lowering.

    Delegates to :func:`emit_rational_power_statements` so ``q in {1, 2, 3, 4, 6}``
    compile to ``sqrt``/``rsqrt``/``cbrt`` and minimal multiply chains across
    both standalone and fused CPU/CUDA AOT kernels, falling back to ``pow`` for
    higher denominators or large numerators.
    """
    exp_frac = Fraction(*exponent)
    lowered = emit_rational_power_statements(
        var,
        exp_frac,
        ctype="double",
        one_literal="1.0",
        mul=lambda a, b: f"({a} * {b})",
        div=lambda a, b: f"({a} / {b})",
        sqrt=(lambda x: f"sqrt({x})") if cuda else (lambda x: f"std::sqrt({x})"),
        cbrt=(lambda x: f"cbrt({x})") if cuda else (lambda x: f"std::cbrt({x})"),
        rsqrt=(lambda x: f"rsqrt({x})") if cuda else None,
        prefix=prefix,
    )
    if lowered is not None:
        return lowered
    pow_fn = "pow" if cuda else "std::pow"
    return [], f"{pow_fn}({var}, {float(exp_frac).hex()})"


def _broadcast_coord_decode_lines(
    iter_spec: TensorSpec,
    needed_axes: set[int],
    shape_spec: RuntimeShapeSpec,
    *,
    flat_var: str,
    indent: str,
) -> list[str]:
    """Emit minimal coordinate decoding for absorbed non-scalar broadcasts."""
    if not needed_axes:
        return []
    rank = len(iter_spec.indices)
    min_ax = min(needed_axes)
    lines = [f"{indent}std::size_t aot_rem = {flat_var};"]
    for axis in range(rank - 1, min_ax - 1, -1):
        dim = shape_spec.dimension_for_index(iter_spec.indices[axis])
        if axis in needed_axes:
            if axis == 0:
                lines.append(f"{indent}const std::size_t aot_c{axis} = aot_rem;")
            else:
                lines.append(
                    f"{indent}const std::size_t aot_c{axis} = aot_rem % ({dim});"
                )
        if axis > min_ax:
            lines.append(f"{indent}aot_rem /= ({dim});")
    return lines


def _emit_cpu_fused_group(
    group: FusedElementwiseGroup,
    out_ptr: str,
    names: dict[Node, str],
    shape_spec: RuntimeShapeSpec,
    *,
    residual_add: _ResidualAddPlan | None = None,
) -> list[str]:
    """Emit one fused vectorizable (and OpenMP-capable) C++ loop with fail-closed checks."""
    is_reduce = group.is_full_reduce
    iter_spec = group.root.inputs[0].spec if is_reduce else group.root.spec
    elem_members = group.members[:-1] if is_reduce else group.members
    iter_size = _spec_size(iter_spec, shape_spec, checked=True)

    local_var: dict[Node, str] = {}
    ops_present = {m.op for m in elem_members}
    needed_axes: set[int] = {
        ax for m in elem_members if m.op == "broadcast" for ax in m.attrs["axes"]
    }
    for m in elem_members:
        if m.op == "transpose":
            needed_axes.update(range(len(m.attrs["axes"])))

    err_flags: list[tuple[str, str]] = []
    if "divide" in ops_present:
        err_flags.append(("aot_err_zero_div", "zero AOT denominator"))
    if "sqrt" in ops_present:
        err_flags.append(("aot_err_neg_sqrt", "negative AOT sqrt"))
    if "log" in ops_present:
        err_flags.append(("aot_err_nonpos_log", "nonpositive AOT log"))
    if "power" in ops_present:
        err_flags.append(("aot_err_nonpos_pow", "nonpositive AOT power base"))
    if "scaled_bilinear" in ops_present:
        err_flags.append(("aot_err_scaled_bilinear", "nonfinite AOT scaled_bilinear"))
    err_flags.append(("aot_err_nonfinite", "nonfinite AOT fused elementwise"))

    lines: list[str] = ["  {", f"    const std::size_t aot_n = {iter_size};"]
    for flag, _ in err_flags:
        lines.append(f"    int {flag} = 0;")
    if is_reduce:
        lines.append("    double aot_acc = 0.0;")

    # Hoist scalar broadcasts outside the hot loop so GCC/Clang broadcast them
    # once into vector registers without per-element loads.
    hoisted_scalar: dict[Node, str] = {}
    for k, member in enumerate(elem_members):
        if member.op == "broadcast" and not member.attrs["axes"]:
            b_src = member.inputs[0]
            if b_src not in group.absorbed:
                sname = f"aot_bc{k}"
                hoisted_scalar[member] = sname
                lines.append(
                    f"    const double {sname} = (aot_n > 0) ? {names[b_src]}[0] : 0.0;"
                )

    omp_clauses: list[str] = []
    if is_reduce:
        omp_clauses.append("reduction(+:aot_acc)")
    omp_clauses.append(f"reduction(|:{', '.join(flag for flag, _ in err_flags)})")
    lines += [
        "#ifdef _OPENMP",
        f"#pragma omp parallel for {' '.join(omp_clauses)} if(aot_n >= 16384)",
        "#endif",
        "    for (std::size_t aot_i = 0; aot_i < aot_n; ++aot_i) {",
    ]
    lines += _broadcast_coord_decode_lines(
        iter_spec, needed_axes, shape_spec, flat_var="aot_i", indent="      "
    )

    def _ref(src: Node) -> str:
        if src in local_var:
            return local_var[src]
        return f"{names[src]}[aot_i]"

    for k, member in enumerate(elem_members):
        v = f"aot_v{k}"
        local_var[member] = v
        mop = member.op
        if mop == "constant":
            _, val = _classify_constant(member)
            lines.append(f"      const double {v} = {float(val).hex()};")
        elif mop == "broadcast":
            b_src = member.inputs[0]
            axes = tuple(member.attrs["axes"])
            if b_src in local_var:
                lines.append(f"      const double {v} = {local_var[b_src]};")
            elif not axes:
                lines.append(f"      const double {v} = {hoisted_scalar[member]};")
            else:
                src_idx = _flat_coords_expr(
                    [f"aot_c{a}" for a in axes], b_src.spec, shape_spec
                )
                lines.append(f"      const double {v} = {names[b_src]}[{src_idx}];")
        elif mop == "transpose":
            t_src = member.inputs[0]
            axes = tuple(member.attrs["axes"])
            src_coords = [""] * len(axes)
            for out_ax, src_ax in enumerate(axes):
                src_coords[src_ax] = f"aot_c{out_ax}"
            src_idx = _flat_coords_expr(src_coords, t_src.spec, shape_spec)
            lines.append(f"      const double {v} = {names[t_src]}[{src_idx}];")
        elif mop == "stop_gradient":
            lines.append(f"      const double {v} = {_ref(member.inputs[0])};")
        elif mop == "add":
            if member is group.root and residual_add is not None:
                terms = [
                    f"{out_ptr}[aot_i]",
                    *(
                        f"{_fraction_hex(coeff)} * {_ref(src)}"
                        for src, coeff in residual_add.terms
                    ),
                ]
            else:
                terms = [
                    f"{_fraction_hex(coeff)} * {_ref(src)}"
                    for src, coeff in zip(
                        member.inputs, member.attrs["coefficients"], strict=True
                    )
                ]
            lines.append(f"      const double {v} = {' + '.join(terms)};")
        elif mop == "multiply":
            lines.append(
                f"      const double {v} = {_ref(member.inputs[0])} * {_ref(member.inputs[1])};"
            )
        elif mop == "divide":
            a, b = _ref(member.inputs[0]), _ref(member.inputs[1])
            lines.append(f"      const double aot_d{k} = {b};")
            lines.append(f"      if (aot_d{k} == 0.0) aot_err_zero_div = 1;")
            lines.append(
                f"      const double {v} = (aot_d{k} == 0.0) ? std::numeric_limits<double>::quiet_NaN() : ({a} / aot_d{k});"
            )
        elif mop == "power":
            a = _ref(member.inputs[0])
            setup, expr = _lower_aot_power(
                f"aot_b{k}", member.attrs["exponent"], cuda=False, prefix=f"aot_pw{k}"
            )
            lines.append(f"      const double aot_b{k} = {a};")
            lines.append(
                f"      const bool aot_ok_p{k} = (aot_b{k} > 0.0) && std::isfinite(aot_b{k});"
            )
            lines.append(f"      if (!aot_ok_p{k}) aot_err_nonpos_pow = 1;")
            lines.append(
                f"      double {v} = std::numeric_limits<double>::quiet_NaN();"
            )
            lines.append(f"      if (aot_ok_p{k}) {{")
            for stmt in setup:
                lines.append(f"        {stmt}")
            lines.append(f"        {v} = {expr};")
            lines.append("      }")
        elif mop == "sqrt":
            a = _ref(member.inputs[0])
            lines.append(f"      const double aot_x{k} = {a};")
            lines.append(f"      const bool aot_ok_s{k} = (aot_x{k} >= 0.0);")
            lines.append(f"      if (!aot_ok_s{k}) aot_err_neg_sqrt = 1;")
            lines.append(
                f"      const double {v} = aot_ok_s{k} ? std::sqrt(aot_x{k}) : std::numeric_limits<double>::quiet_NaN();"
            )
        elif mop == "log":
            a = _ref(member.inputs[0])
            lines.append(f"      const double aot_x{k} = {a};")
            lines.append(f"      const bool aot_ok_l{k} = (aot_x{k} > 0.0);")
            lines.append(f"      if (!aot_ok_l{k}) aot_err_nonpos_log = 1;")
            lines.append(
                f"      const double {v} = aot_ok_l{k} ? std::log(aot_x{k}) : std::numeric_limits<double>::quiet_NaN();"
            )
        elif mop == "exp":
            lines.append(
                f"      const double {v} = std::exp({_ref(member.inputs[0])});"
            )
        elif mop == "scaled_bilinear":
            args = ", ".join(_ref(src) for src in member.inputs)
            lines.append(f"      double {v} = 0.0;")
            lines.append(
                f"      if (!generated_scaled_bilinear({args}, {v})) {{ aot_err_scaled_bilinear = 1; {v} = std::numeric_limits<double>::quiet_NaN(); }}"
            )
        else:
            raise ValueError(f"unsupported fused CPU elementwise op: {mop!r}")
        if mop not in ("constant", "broadcast"):
            lines.append(f"      if (!std::isfinite({v})) aot_err_nonfinite = 1;")

    if is_reduce:
        src_var = local_var[group.root.inputs[0]]
        lines.append(f"      aot_acc += {src_var};")
    else:
        root_var = local_var[group.root]
        lines.append(f"      {out_ptr}[aot_i] = {root_var};")
    lines.append("    }")
    for flag, msg in err_flags:
        lines.append(f'    if ({flag}) throw std::runtime_error("{msg}");')
    if is_reduce:
        lines.append(
            '    if (!std::isfinite(aot_acc)) throw std::runtime_error("nonfinite AOT reduce");'
        )
        lines.append(f"    {out_ptr}[0] = aot_acc;")
    lines.append("  }")
    return lines


def _emit_cuda_fused_group(
    group: FusedElementwiseGroup,
    node_idx: int,
    fn_name: str,
    out_ptr: str,
    names: dict[Node, str],
    shape_spec: RuntimeShapeSpec,
    kernels: list[str],
    *,
    residual_add: _ResidualAddPlan | None = None,
) -> list[str]:
    """Emit one fused CUDA kernel computing ``group`` in registers."""
    is_reduce = group.is_full_reduce
    iter_spec = group.root.inputs[0].spec if is_reduce else group.root.spec
    elem_members = group.members[:-1] if is_reduce else group.members
    iter_size = _spec_size(iter_spec, shape_spec, checked=True)
    need_dims = group.has_indexed_view
    needed_axes: set[int] = {
        ax for m in elem_members if m.op == "broadcast" for ax in m.attrs["axes"]
    }
    for m in elem_members:
        if m.op == "transpose":
            needed_axes.update(range(len(m.attrs["axes"])))

    kname = f"{fn_name}_kf{node_idx}"
    if residual_add is not None:
        # Exclude direct GEMM inputs already accumulated in-place into `out`
        # unless another absorbed member inside the group also reads them.
        keep_root_srcs = {src for src, _ in residual_add.terms}
        other_member_srcs = {
            src for m in elem_members if m is not group.root for src in m.inputs
        }
        active_externals = tuple(
            ext
            for ext in group.external_inputs
            if ext in keep_root_srcs or ext in other_member_srcs
        )
    else:
        active_externals = group.external_inputs
    ext_index = {ext: idx for idx, ext in enumerate(active_externals)}
    in_params = ", ".join(
        f"const double* a{idx}" for idx in range(len(active_externals))
    )
    in_args = ", ".join(names[ext] for ext in active_externals)
    sig_inputs = (in_params + ", ") if in_params else ""
    call_inputs = (in_args + ", ") if in_args else ""
    sig_dims = f", {shape_spec.all_dim_params()}" if need_dims else ""
    call_dims = f", {shape_spec.all_dim_args()}" if need_dims else ""

    if is_reduce:
        kbody = [
            f"static __global__ void {kname}({sig_inputs}double* out, std::size_t aot_n{sig_dims}) {{",
            "  double aot_sum = 0.0;",
            "  bool aot_thread_valid = true;",
            "  const std::size_t aot_tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
            "  const std::size_t aot_stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;",
            "  for (std::size_t aot_flat = aot_tid; aot_flat < aot_n; aot_flat += aot_stride) {",
            "    bool aot_valid = true;",
        ]
        indent = "    "
    else:
        kbody = [
            f"static __global__ void {kname}({sig_inputs}double* out, std::size_t aot_n{sig_dims}) {{",
            "  const std::size_t aot_flat = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
            "  if (aot_flat >= aot_n) return;",
            "  bool aot_valid = true;",
        ]
        indent = "  "

    kbody += _broadcast_coord_decode_lines(
        iter_spec, needed_axes, shape_spec, flat_var="aot_flat", indent=indent
    )
    local_var: dict[Node, str] = {}

    def _ref(src: Node) -> str:
        if src in local_var:
            return local_var[src]
        return f"a{ext_index[src]}[aot_flat]"

    for k, member in enumerate(elem_members):
        v = f"aot_v{k}"
        local_var[member] = v
        mop = member.op
        if mop == "constant":
            _, val = _classify_constant(member)
            kbody.append(f"{indent}const double {v} = {float(val).hex()};")
        elif mop == "broadcast":
            b_src = member.inputs[0]
            axes = tuple(member.attrs["axes"])
            if b_src in local_var:
                kbody.append(f"{indent}const double {v} = {local_var[b_src]};")
            elif not axes:
                kbody.append(f"{indent}const double {v} = a{ext_index[b_src]}[0];")
            else:
                src_idx = _flat_coords_expr(
                    [f"aot_c{a}" for a in axes], b_src.spec, shape_spec
                )
                kbody.append(
                    f"{indent}const double {v} = a{ext_index[b_src]}[{src_idx}];"
                )
        elif mop == "transpose":
            t_src = member.inputs[0]
            axes = tuple(member.attrs["axes"])
            src_coords = [""] * len(axes)
            for out_ax, src_ax in enumerate(axes):
                src_coords[src_ax] = f"aot_c{out_ax}"
            src_idx = _flat_coords_expr(src_coords, t_src.spec, shape_spec)
            kbody.append(f"{indent}const double {v} = a{ext_index[t_src]}[{src_idx}];")
        elif mop == "stop_gradient":
            kbody.append(f"{indent}const double {v} = {_ref(member.inputs[0])};")
        elif mop == "add":
            if member is group.root and residual_add is not None:
                terms = [
                    "out[aot_flat]",
                    *(
                        f"{_fraction_hex(coeff)} * {_ref(src)}"
                        for src, coeff in residual_add.terms
                    ),
                ]
            else:
                terms = [
                    f"{_fraction_hex(coeff)} * {_ref(src)}"
                    for src, coeff in zip(
                        member.inputs, member.attrs["coefficients"], strict=True
                    )
                ]
            kbody.append(f"{indent}const double {v} = {' + '.join(terms)};")
        elif mop == "multiply":
            kbody.append(
                f"{indent}const double {v} = {_ref(member.inputs[0])} * {_ref(member.inputs[1])};"
            )
        elif mop == "divide":
            a, b = _ref(member.inputs[0]), _ref(member.inputs[1])
            kbody.append(f"{indent}const double aot_d{k} = {b};")
            kbody.append(f"{indent}if (aot_d{k} == 0.0) aot_valid = false;")
            kbody.append(
                f"{indent}const double {v} = (aot_d{k} == 0.0) ? NAN : ({a} / aot_d{k});"
            )
        elif mop == "power":
            a = _ref(member.inputs[0])
            setup, expr = _lower_aot_power(
                f"aot_b{k}", member.attrs["exponent"], cuda=True, prefix=f"aot_pw{k}"
            )
            kbody.append(f"{indent}const double aot_b{k} = {a};")
            kbody.append(
                f"{indent}const bool aot_ok_p{k} = (aot_b{k} > 0.0 && isfinite(aot_b{k}));"
            )
            kbody.append(f"{indent}if (!aot_ok_p{k}) aot_valid = false;")
            kbody.append(f"{indent}double {v} = NAN;")
            kbody.append(f"{indent}if (aot_ok_p{k}) {{")
            for stmt in setup:
                kbody.append(f"{indent}  {stmt}")
            kbody.append(f"{indent}  {v} = {expr};")
            kbody.append(f"{indent}}}")
        elif mop == "sqrt":
            a = _ref(member.inputs[0])
            kbody.append(f"{indent}const double aot_x{k} = {a};")
            kbody.append(f"{indent}const bool aot_ok_s{k} = (aot_x{k} >= 0.0);")
            kbody.append(f"{indent}if (!aot_ok_s{k}) aot_valid = false;")
            kbody.append(
                f"{indent}const double {v} = aot_ok_s{k} ? sqrt(aot_x{k}) : NAN;"
            )
        elif mop == "log":
            a = _ref(member.inputs[0])
            kbody.append(f"{indent}const double aot_x{k} = {a};")
            kbody.append(f"{indent}const bool aot_ok_l{k} = (aot_x{k} > 0.0);")
            kbody.append(f"{indent}if (!aot_ok_l{k}) aot_valid = false;")
            kbody.append(
                f"{indent}const double {v} = aot_ok_l{k} ? log(aot_x{k}) : NAN;"
            )
        elif mop == "exp":
            a = _ref(member.inputs[0])
            kbody.append(f"{indent}const double aot_x{k} = {a};")
            kbody.append(f"{indent}const bool aot_ok_e{k} = isfinite(aot_x{k});")
            kbody.append(f"{indent}if (!aot_ok_e{k}) aot_valid = false;")
            kbody.append(
                f"{indent}const double {v} = aot_ok_e{k} ? exp(aot_x{k}) : NAN;"
            )
        elif mop == "scaled_bilinear":
            args = ", ".join(_ref(src) for src in member.inputs)
            kbody.append(f"{indent}double {v} = 0.0;")
            kbody.append(
                f"{indent}if (!generated_scaled_bilinear_device({args}, {v})) {{ aot_valid = false; {v} = NAN; }}"
            )
        else:
            raise ValueError(f"unsupported fused CUDA elementwise op: {mop!r}")
        if mop not in ("constant", "broadcast"):
            kbody.append(f"{indent}if (!isfinite({v})) aot_valid = false;")

    if is_reduce:
        src_var = local_var[group.root.inputs[0]]
        kbody += [
            f"{indent}if (!aot_valid) aot_thread_valid = false;",
            f"{indent}aot_sum += aot_valid ? {src_var} : NAN;",
            "  }",
            "  if (!aot_thread_valid) aot_sum = NAN;",
            "  const double block_sum = block_reduce_sum_256(aot_sum);",
            "  if (threadIdx.x == 0U) atomicAdd(out, block_sum);",
            "}",
        ]
        kernels.append("\n".join(kbody))
        return [
            f'  check_cuda_call(cudaMemsetAsync({out_ptr}, 0, sizeof(double), stream), "AOT CUDA fused reduce zero");',
            f'  if ({iter_size}) {{ {kname}<<<cuda_reduce_grid({iter_size}), 256, 0, stream>>>({call_inputs}{out_ptr}, {iter_size}{call_dims}); check_cuda_call(cudaGetLastError(), "AOT CUDA fused reduce"); }}',
        ]

    kbody.append(f"  out[aot_flat] = aot_valid ? {local_var[group.root]} : NAN;")
    kbody.append("}")
    kernels.append("\n".join(kbody))
    return [
        f'  if ({iter_size}) {{ {kname}<<<cuda_grid({iter_size}), 256, 0, stream>>>({call_inputs}{out_ptr}, {iter_size}{call_dims}); check_cuda_call(cudaGetLastError(), "AOT CUDA fused"); }}'
    ]


@dataclass(frozen=True)
class RuntimeAotSpecialization:
    """Specialized TensorIR graph dispatched when a runtime condition holds.

    Its inputs and outputs must be subsets of the parent
    :class:`RuntimeAotFunction`'s inputs and outputs; omitted inputs are neither
    null-checked nor read, and omitted outputs return ``nullptr``.
    """

    suffix: str
    condition: str
    program: Program

    def __post_init__(self) -> None:
        _check_ident(self.suffix, "specialization suffix")
        if not self.condition.strip():
            raise ValueError("specialization condition must be non-empty")


@dataclass(frozen=True)
class RuntimeAotFunction:
    """One named TensorIR program to bundle into an emitted AOT header."""

    name: str
    program: Program
    inputs_struct: str | None = None
    outputs_struct: str | None = None
    runtime_checks: tuple[tuple[str, str], ...] = ()
    specializations: tuple[RuntimeAotSpecialization, ...] = ()

    def __post_init__(self) -> None:
        _check_ident(self.name, "AOT function name")
        if self.inputs_struct is not None:
            _check_ident(self.inputs_struct, "inputs struct name")
        if self.outputs_struct is not None:
            _check_ident(self.outputs_struct, "outputs struct name")
        seen_suffixes: set[str] = set()
        primary_inputs = set(_ordered_inputs(self.program))
        primary_outputs = set(self.program.outputs)
        for spec in self.specializations:
            if spec.suffix in seen_suffixes:
                raise ValueError(f"duplicate specialization suffix {spec.suffix!r}")
            seen_suffixes.add(spec.suffix)
            extra_in = set(_ordered_inputs(spec.program)) - primary_inputs
            if extra_in:
                raise ValueError(
                    f"specialization {spec.suffix!r} introduces inputs {sorted(extra_in)} absent from {self.name}"
                )
            extra_out = set(spec.program.outputs) - primary_outputs
            if extra_out:
                raise ValueError(
                    f"specialization {spec.suffix!r} introduces outputs {sorted(extra_out)} absent from {self.name}"
                )

    def runtime_check_stmts(self) -> list[str]:
        return _emit_runtime_check_stmts(self.runtime_checks)

    def all_programs(self) -> tuple[Program, ...]:
        return (self.program, *(spec.program for spec in self.specializations))


def _scaled_bilinear_cpu_helper() -> str:
    return r"""inline bool generated_scaled_bilinear(
    double a, double b, double c, double d, double e, double f, double& out) {
  if (e == 0.0 || f == 0.0) return false;
  int ea, eb, ec, ed, ee, ef;
  const double ma = std::frexp(a, &ea), mb = std::frexp(b, &eb);
  const double mc = std::frexp(c, &ec), md = std::frexp(d, &ed);
  const double me = std::frexp(e, &ee), mf = std::frexp(f, &ef);
  double p = ma * mb, q = mc * md;
  double pe = std::fma(ma, mb, -p), qe = std::fma(mc, md, -q);
  const int ep = ea + eb, eq = ec + ed;
  const int exponent = p == 0.0 ? eq : (q == 0.0 ? ep : std::max(ep, eq));
  constexpr int limit = 110;
  const int dp = ep - exponent, dq = eq - exponent;
  if (dp < -limit) { p = 0.0; pe = 0.0; } else { p = std::scalbn(p, dp); pe = std::scalbn(pe, dp); }
  if (dq < -limit) { q = 0.0; qe = 0.0; } else { q = std::scalbn(q, dq); qe = std::scalbn(qe, dq); }
  const double difference = p - q, tail = difference - p;
  const double residual = (p - (difference - tail)) - (q + tail);
  const double numerator = difference + ((pe - qe) + residual);
  out = std::scalbn(numerator / (me * mf), exponent - ee - ef);
  return std::isfinite(out);
}"""


def _common_preamble(namespace: str, *, include_scaled_bilinear: bool) -> list[str]:
    lines = [
        f"namespace {namespace} {{",
        "inline std::size_t checked_add(std::size_t a, std::size_t b) {",
        '  if (b > std::numeric_limits<std::size_t>::max() - a) throw std::length_error("AOT tensor size overflow");',
        "  return a + b;",
        "}",
        "inline std::size_t checked_product(std::initializer_list<std::size_t> values) {",
        "  for (auto v : values) {",
        "    if (v == 0) return 0;",
        "  }",
        "  std::size_t result = 1;",
        "  for (auto v : values) {",
        '    if (result > std::numeric_limits<std::size_t>::max() / v) throw std::length_error("AOT tensor size overflow");',
        "    result *= v;",
        "  }",
        "  return result;",
        "}",
    ]
    if include_scaled_bilinear:
        lines.append(_scaled_bilinear_cpu_helper())
    return lines


def _emit_cpu_gemm_helper() -> list[str]:
    return [
        "using HostGemmFn = void(*)(bool trans_a, bool trans_b, std::size_t m, std::size_t n, std::size_t k,",
        "                           double alpha, const double* a, std::size_t lda,",
        "                           const double* b, std::size_t ldb, double beta,",
        "                           double* c, std::size_t ldc);",
        "inline void default_row_major_gemm(bool trans_a, bool trans_b, std::size_t m, std::size_t n, std::size_t k,",
        "                                   double alpha, const double* a, std::size_t lda,",
        "                                   const double* b, std::size_t ldb, double beta,",
        "                                   double* c, std::size_t ldc) {",
        "  for (std::size_t i = 0; i < m; ++i) {",
        "    for (std::size_t j = 0; j < n; ++j) {",
        "      double acc = 0.0;",
        "      for (std::size_t p = 0; p < k; ++p) {",
        "        const double av = trans_a ? a[p * lda + i] : a[i * lda + p];",
        "        const double bv = trans_b ? b[j * ldb + p] : b[p * ldb + j];",
        "        acc += av * bv;",
        "      }",
        "      c[i * ldc + j] = (beta == 0.0 ? 0.0 : beta * c[i * ldc + j]) + alpha * acc;",
        "    }",
        "  }",
        "}",
        "inline void run_row_major_gemm(HostGemmFn gemm, bool trans_a, bool trans_b,",
        "                               std::size_t batch, std::size_t m, std::size_t n, std::size_t k,",
        "                               double alpha, const double* a, const double* b, double* c,",
        "                               double beta = 0.0) {",
        "  if (batch == 0 || m == 0 || n == 0) return;",
        "  const std::size_t total = checked_product({batch, m, n});",
        "  if (k == 0) {",
        "    if (beta == 0.0) { std::fill_n(c, total, 0.0); return; }",
        "    for (std::size_t idx = 0; idx < total; ++idx) {",
        "      if (beta != 1.0) c[idx] *= beta;",
        '      if (!std::isfinite(c[idx])) throw std::runtime_error("nonfinite AOT GEMM output");',
        "    }",
        "    return;",
        "  }",
        "  const HostGemmFn fn = gemm ? gemm : &default_row_major_gemm;",
        "  const std::size_t lda = trans_a ? m : k;",
        "  const std::size_t ldb = trans_b ? k : n;",
        "  const std::size_t stride_a = checked_product({m, k});",
        "  const std::size_t stride_b = checked_product({k, n});",
        "  const std::size_t stride_c = checked_product({m, n});",
        "  for (std::size_t bi = 0; bi < batch; ++bi) {",
        "    fn(trans_a, trans_b, m, n, k, alpha, a + bi * stride_a, lda, b + bi * stride_b, ldb, beta, c + bi * stride_c, n);",
        "  }",
        "  for (std::size_t idx = 0; idx < total; ++idx) {",
        '    if (!std::isfinite(c[idx])) throw std::runtime_error("nonfinite AOT GEMM output");',
        "  }",
        "}",
        "inline void run_cpu_batched_transpose(const double* src, double* dst,",
        "                                      std::size_t batch, std::size_t rows, std::size_t cols) {",
        "  if (batch == 0 || rows == 0 || cols == 0) return;",
        "  constexpr std::size_t kTile = 16;",
        "  const std::size_t rc = rows * cols;",
        "  const std::size_t row_tiles = (rows + kTile - 1) / kTile;",
        "  const std::size_t col_tiles = (cols + kTile - 1) / kTile;",
        "  const std::size_t rc_tiles = row_tiles * col_tiles;",
        "  const std::size_t total_tiles = batch * rc_tiles;",
        "#ifdef _OPENMP",
        "  const std::size_t total = batch * rc;",
        "#pragma omp parallel for schedule(static) if(total >= 16384)",
        "#endif",
        "  for (std::size_t t = 0; t < total_tiles; ++t) {",
        "    const std::size_t b = t / rc_tiles;",
        "    const std::size_t tile_rem = t - b * rc_tiles;",
        "    const std::size_t rt = tile_rem / col_tiles;",
        "    const std::size_t ct = tile_rem - rt * col_tiles;",
        "    const std::size_t r0 = rt * kTile;",
        "    const std::size_t c0 = ct * kTile;",
        "    const std::size_t r_len = (r0 + kTile < rows) ? kTile : (rows - r0);",
        "    const std::size_t c_len = (c0 + kTile < cols) ? kTile : (cols - c0);",
        "    const double* s_base = src + b * rc;",
        "    double* d_base = dst + b * rc;",
        "    double buf[kTile][kTile + 1];",
        "    for (std::size_t r = 0; r < r_len; ++r) {",
        "      const double* s_row = s_base + (r0 + r) * cols + c0;",
        "      for (std::size_t c = 0; c < c_len; ++c) {",
        "        buf[c][r] = s_row[c];",
        "      }",
        "    }",
        "    for (std::size_t c = 0; c < c_len; ++c) {",
        "      double* d_row = d_base + (c0 + c) * rows + r0;",
        "      for (std::size_t r = 0; r < r_len; ++r) {",
        "        d_row[r] = buf[c][r];",
        "      }",
        "    }",
        "  }",
        "}",
    ]


def _work_terms_lines(
    program: Program, shape_spec: RuntimeShapeSpec, *, indent: str = "  "
) -> list[str]:
    terms: Counter[tuple[str, ...]] = Counter()
    for node in _execution_nodes(program):
        if node.op == "einsum":
            dims = _label_dims(node, shape_spec)
            terms[tuple(sorted(dims.values()))] += 1
    lines = [f"{indent}std::size_t total = 0;"]
    for dims, count in sorted(terms.items()):
        factors = ", ".join((str(count), *dims))
        lines.append(
            f"{indent}total = checked_add(total, checked_product({{{factors}}}));"
        )
    lines.append(f"{indent}return total;")
    return lines


def _emit_work_query(fn: RuntimeAotFunction, shape_spec: RuntimeShapeSpec) -> list[str]:
    lines = [
        f"inline std::size_t {fn.name}_contraction_work({shape_spec.dim_params()}) {{",
        *(f"  (void){dim};" for dim in shape_spec.dimensions),
        *shape_spec.runtime_check_stmts(),
        *fn.runtime_check_stmts(),
        *shape_spec.derived_decls(),
    ]
    for spec in fn.specializations:
        lines.append(f"  if ({spec.condition}) {{")
        lines += _work_terms_lines(spec.program, shape_spec, indent="    ")
        lines.append("  }")
    lines += _work_terms_lines(fn.program, shape_spec, indent="  ")
    lines.append("}")
    return lines


def _arena_size_lines(arena: SymbolicArenaPlan, *, indent: str = "  ") -> list[str]:
    lines = [f"{indent}std::size_t required = 0;"]
    for size_expr in arena.sizes:
        lines.append(f"{indent}required = checked_add(required, {size_expr});")
    lines.append(f"{indent}return required;")
    return lines


def _emit_arena_query(
    fn: RuntimeAotFunction,
    arena: SymbolicArenaPlan,
    spec_arenas: Mapping[str, SymbolicArenaPlan],
    shape_spec: RuntimeShapeSpec,
) -> list[str]:
    lines = [
        f"inline std::size_t {fn.name}_arena_elements({shape_spec.dim_params()}) {{",
        *(f"  (void){dim};" for dim in shape_spec.dimensions),
        *shape_spec.runtime_check_stmts(),
        *fn.runtime_check_stmts(),
        *shape_spec.derived_decls(),
    ]
    for spec in fn.specializations:
        lines.append(f"  if ({spec.condition}) {{")
        lines += _arena_size_lines(spec_arenas[spec.suffix], indent="    ")
        lines.append("  }")
    lines += _arena_size_lines(arena, indent="  ")
    lines.append("}")
    return lines


def _emit_nested_loops(
    dims: list[str],
    vars_: list[str],
    body_lines: list[str],
    *,
    base_indent: str = "  ",
    track_flat: bool = False,
    omp_parallel: bool = False,
    size_expr: str | None = None,
) -> list[str]:
    """Emit division-free nested loops over symbolic extents (no flat % /).

    When ``omp_parallel=True`` and ``track_flat=True``, each outer iteration
    computes its starting flat offset directly from outer loop coordinates so
    OpenMP parallel execution is completely race-free and division-free.
    """
    if not dims:
        if track_flat:
            return [
                f"{base_indent}{{",
                f"{base_indent}  const std::size_t flat = 0;",
                *(f"{base_indent}  {line}" for line in body_lines),
                f"{base_indent}}}",
            ]
        return [f"{base_indent}{line}" for line in body_lines]
    if omp_parallel and track_flat:
        total_expr = size_expr if size_expr is not None else _product_expr(dims)
        lines = [
            f"{base_indent}{{",
            f"{base_indent}  const std::size_t aot_n = {total_expr};",
            f"{base_indent}  if (aot_n) {{",
        ]
        if len(dims) == 1:
            lines += [
                "#ifdef _OPENMP",
                "#pragma omp parallel for schedule(static) if(aot_n >= 16384)",
                "#endif",
                f"{base_indent}    for (std::size_t {vars_[0]} = 0; {vars_[0]} < ({dims[0]}); ++{vars_[0]}) {{",
                f"{base_indent}      const std::size_t flat = {vars_[0]};",
                *(f"{base_indent}      {line}" for line in body_lines),
                f"{base_indent}    }}",
                f"{base_indent}  }}",
                f"{base_indent}}}",
            ]
            return lines
        inner_stride = _product_expr(dims[2:])
        if len(dims) > 2:
            lines.append(
                f"{base_indent}    const std::size_t aot_stride = {inner_stride};"
            )
        lines += [
            "#ifdef _OPENMP",
            "#pragma omp parallel for collapse(2) schedule(static) if(aot_n >= 16384)",
            "#endif",
            f"{base_indent}    for (std::size_t {vars_[0]} = 0; {vars_[0]} < ({dims[0]}); ++{vars_[0]}) {{",
            f"{base_indent}      for (std::size_t {vars_[1]} = 0; {vars_[1]} < ({dims[1]}); ++{vars_[1]}) {{",
        ]
        if len(dims) == 2:
            lines.append(
                f"{base_indent}        const std::size_t flat = {vars_[0]} * ({dims[1]}) + {vars_[1]};"
            )
            for line in body_lines:
                lines.append(f"{base_indent}        {line}")
        else:
            lines.append(
                f"{base_indent}        std::size_t flat = ({vars_[0]} * ({dims[1]}) + {vars_[1]}) * aot_stride;"
            )
            indent = f"{base_indent}        "
            for var, dim in zip(vars_[2:], dims[2:], strict=True):
                lines.append(
                    f"{indent}for (std::size_t {var} = 0; {var} < ({dim}); ++{var}) {{"
                )
                indent += "  "
            for line in body_lines:
                lines.append(f"{indent}{line}")
            lines.append(f"{indent}++flat;")
            for _ in dims[2:]:
                indent = indent[:-2]
                lines.append(f"{indent}}}")
        lines += [
            f"{base_indent}      }}",
            f"{base_indent}    }}",
            f"{base_indent}  }}",
            f"{base_indent}}}",
        ]
        return lines
    lines = []
    indent = base_indent
    if track_flat:
        lines.append(f"{indent}{{")
        indent += "  "
        lines.append(f"{indent}std::size_t flat = 0;")
    for var, dim in zip(vars_, dims, strict=True):
        lines.append(
            f"{indent}for (std::size_t {var} = 0; {var} < ({dim}); ++{var}) {{"
        )
        indent += "  "
    for line in body_lines:
        lines.append(f"{indent}{line}")
    if track_flat:
        lines.append(f"{indent}++flat;")
    for _ in dims:
        indent = indent[:-2]
        lines.append(f"{indent}}}")
    if track_flat:
        indent = indent[:-2]
        lines.append(f"{indent}}}")
    return lines


def _emit_cpu_node(
    node: Node,
    out_ptr: str,
    names: dict[Node, str],
    shape_spec: RuntimeShapeSpec,
    *,
    gemm_override: _GemmAccumOverride | None = None,
    residual_add: _ResidualAddPlan | None = None,
) -> list[str]:
    size = _spec_size(node.spec, shape_spec, checked=True)
    lines: list[str] = []
    op = node.op
    if op == "constant":
        kind, value = _classify_constant(node)
        if kind == "scalar":
            lines.append(f"  {out_ptr}[0] = {float(value).hex()};")
        elif kind == "uniform":
            lines.append(f"  std::fill_n({out_ptr}, {size}, {float(value).hex()});")
        elif kind == "identity":
            n = shape_spec.dimension_for_index(node.spec.indices[0])
            lines += [
                f"  std::fill_n({out_ptr}, {size}, 0.0);",
                f"  for (std::size_t i = 0; i < {n}; ++i) {out_ptr}[i * ({n}) + i] = 1.0;",
            ]
    elif op == "stop_gradient":
        lines.append(f"  std::copy_n({names[node.inputs[0]]}, {size}, {out_ptr});")
    elif op == "add":
        if residual_add is not None:
            if not residual_add.terms:
                return []
            terms = [
                f"{out_ptr}[i]",
                *(
                    f"{_fraction_hex(coeff)} * {names[src]}[i]"
                    for src, coeff in residual_add.terms
                ),
            ]
        else:
            terms = [
                f"{_fraction_hex(coeff)} * {names[src]}[i]"
                for src, coeff in zip(
                    node.inputs, node.attrs["coefficients"], strict=True
                )
            ]
        # Single-pass exception-free loop enables GCC/Clang auto-vectorization
        # and OpenMP scaling while preserving fail-closed finiteness checks.
        lines += [
            "  {",
            f"    const std::size_t aot_n = {size};",
            "    int aot_err = 0;",
            "#ifdef _OPENMP",
            "#pragma omp parallel for reduction(|:aot_err) if(aot_n >= 16384)",
            "#endif",
            "    for (std::size_t i = 0; i < aot_n; ++i) {",
            f"      const double aot_v = {' + '.join(terms)};",
            f"      {out_ptr}[i] = aot_v;",
            "      if (!std::isfinite(aot_v)) aot_err = 1;",
            "    }",
            '    if (aot_err) throw std::runtime_error("nonfinite AOT add");',
            "  }",
        ]
    elif op == "multiply":
        a, b = names[node.inputs[0]], names[node.inputs[1]]
        lines += [
            "  {",
            f"    const std::size_t aot_n = {size};",
            "    int aot_err = 0;",
            "#ifdef _OPENMP",
            "#pragma omp parallel for reduction(|:aot_err) if(aot_n >= 16384)",
            "#endif",
            "    for (std::size_t i = 0; i < aot_n; ++i) {",
            f"      const double aot_v = {a}[i] * {b}[i];",
            f"      {out_ptr}[i] = aot_v;",
            "      if (!std::isfinite(aot_v)) aot_err = 1;",
            "    }",
            '    if (aot_err) throw std::runtime_error("nonfinite AOT multiply");',
            "  }",
        ]
    elif op == "divide":
        a, b = names[node.inputs[0]], names[node.inputs[1]]
        lines += [
            "  {",
            f"    const std::size_t aot_n = {size};",
            "    int aot_err_zero = 0;",
            "    int aot_err_nf = 0;",
            "#ifdef _OPENMP",
            "#pragma omp parallel for reduction(|:aot_err_zero, aot_err_nf) if(aot_n >= 16384)",
            "#endif",
            "    for (std::size_t i = 0; i < aot_n; ++i) {",
            f"      const double aot_den = {b}[i];",
            "      if (aot_den == 0.0) {",
            "        aot_err_zero = 1;",
            "      } else {",
            f"        const double aot_v = {a}[i] / aot_den;",
            f"        {out_ptr}[i] = aot_v;",
            "        if (!std::isfinite(aot_v)) aot_err_nf = 1;",
            "      }",
            "    }",
            '    if (aot_err_zero) throw std::runtime_error("zero AOT denominator");',
            '    if (aot_err_nf) throw std::runtime_error("nonfinite AOT divide");',
            "  }",
        ]
    elif op == "power":
        a = names[node.inputs[0]]
        setup, expr = _lower_aot_power(
            "aot_base", node.attrs["exponent"], cuda=False, prefix="aot_pw"
        )
        lines += [
            "  {",
            f"    const std::size_t aot_n = {size};",
            "    int aot_err_dom = 0;",
            "    int aot_err_nf = 0;",
            "#ifdef _OPENMP",
            "#pragma omp parallel for reduction(|:aot_err_dom, aot_err_nf) if(aot_n >= 16384)",
            "#endif",
            "    for (std::size_t i = 0; i < aot_n; ++i) {",
            f"      const double aot_base = {a}[i];",
            "      if (!(aot_base > 0.0) || !std::isfinite(aot_base)) {",
            "        aot_err_dom = 1;",
            "      } else {",
            *(f"        {stmt}" for stmt in setup),
            f"        const double aot_v = {expr};",
            f"        {out_ptr}[i] = aot_v;",
            "        if (!std::isfinite(aot_v)) aot_err_nf = 1;",
            "      }",
            "    }",
            '    if (aot_err_dom) throw std::runtime_error("nonpositive AOT power base");',
            '    if (aot_err_nf) throw std::runtime_error("nonfinite AOT power");',
            "  }",
        ]
    elif op in ("sqrt", "exp", "log"):
        a = names[node.inputs[0]]
        if op == "sqrt":
            dom_cond = "!(aot_arg >= 0.0)"
            dom_msg = "negative AOT sqrt"
        elif op == "log":
            dom_cond = "!(aot_arg > 0.0)"
            dom_msg = "nonpositive AOT log"
        else:
            dom_cond = None
            dom_msg = ""
        lines += [
            "  {",
            f"    const std::size_t aot_n = {size};",
            *(["    int aot_err_dom = 0;"] if dom_cond is not None else []),
            "    int aot_err_nf = 0;",
            "#ifdef _OPENMP",
            f"#pragma omp parallel for reduction(|:{'aot_err_dom, aot_err_nf' if dom_cond is not None else 'aot_err_nf'}) if(aot_n >= 16384)",
            "#endif",
            "    for (std::size_t i = 0; i < aot_n; ++i) {",
            f"      const double aot_arg = {a}[i];",
        ]
        if dom_cond is not None:
            lines += [
                f"      if ({dom_cond}) {{",
                "        aot_err_dom = 1;",
                "      } else {",
                f"        const double aot_v = std::{op}(aot_arg);",
                f"        {out_ptr}[i] = aot_v;",
                "        if (!std::isfinite(aot_v)) aot_err_nf = 1;",
                "      }",
            ]
        else:
            lines += [
                f"      const double aot_v = std::{op}(aot_arg);",
                f"      {out_ptr}[i] = aot_v;",
                "      if (!std::isfinite(aot_v)) aot_err_nf = 1;",
            ]
        lines += [
            "    }",
            *(
                [f'    if (aot_err_dom) throw std::runtime_error("{dom_msg}");']
                if dom_cond is not None
                else []
            ),
            f'    if (aot_err_nf) throw std::runtime_error("nonfinite AOT {op}");',
            "  }",
        ]
    elif op == "scaled_bilinear":
        args = ", ".join(f"{names[src]}[i]" for src in node.inputs)
        lines += [
            f"  for (std::size_t i = 0; i < {size}; ++i) {{",
            "    double value = 0.0;",
            f'    if (!generated_scaled_bilinear({args}, value)) throw std::runtime_error("nonfinite AOT scaled_bilinear");',
            f"    {out_ptr}[i] = value;",
            "  }",
        ]
    elif op == "reshape":
        src = node.inputs[0]
        src_size = _spec_size(src.spec, shape_spec, checked=True)
        lines += [
            f'  if ({src_size} != {size}) throw std::invalid_argument("AOT reshape size mismatch");',
            f"  if ({size}) std::copy_n({names[src]}, {size}, {out_ptr});",
        ]
    elif op == "transpose":
        src = node.inputs[0]
        axes = tuple(node.attrs["axes"])
        dims = [shape_spec.dimension_for_index(idx) for idx in node.spec.indices]
        group_dims, perm = _coalesce_symbolic_transpose(dims, axes)
        if len(perm) <= 1:
            lines.append(f"  if ({size}) std::copy_n({names[src]}, {size}, {out_ptr});")
        elif perm == [1, 0]:
            lines += [
                f"  if ({size}) {{",
                f"    run_cpu_batched_transpose({names[src]}, {out_ptr}, 1, {group_dims[1]}, {group_dims[0]});",
                "  }",
            ]
        elif perm == [0, 2, 1]:
            lines += [
                f"  if ({size}) {{",
                f"    run_cpu_batched_transpose({names[src]}, {out_ptr}, {group_dims[0]}, {group_dims[2]}, {group_dims[1]});",
                "  }",
            ]
        else:
            g_count = len(perm)
            g_vars = [f"aot_g{g}" for g in range(g_count)]
            g_decls = [
                f"    const std::size_t {var} = {dim};"
                for var, dim in zip(g_vars, group_dims, strict=True)
            ]
            if perm[-1] == g_count - 1:
                # Innermost group is contiguous in both source and destination:
                # copy entire inner rows with std::copy_n (vectorized memcpy)
                # instead of scalar element-by-element loops.
                outer_count = g_count - 1
                inner_var = g_vars[-1]
                outer_vars = g_vars[:-1]
                out_coords = [f"c{axis}" for axis in range(outer_count)]
                src_outer_coords = [""] * outer_count
                src_outer_dims = [""] * outer_count
                for out_axis, src_axis in enumerate(perm[:-1]):
                    src_outer_coords[src_axis] = out_coords[out_axis]
                    src_outer_dims[src_axis] = outer_vars[out_axis]
                src_row = _flat_dims_coords_expr(src_outer_coords, src_outer_dims)
                lines.append(f"  if ({size}) {{")
                lines += g_decls
                lines += _emit_nested_loops(
                    outer_vars,
                    out_coords,
                    [
                        f"std::copy_n({names[src]} + ({src_row}) * {inner_var}, {inner_var}, {out_ptr} + flat * {inner_var});"
                    ],
                    base_indent="    ",
                    track_flat=True,
                    omp_parallel=True,
                    size_expr=size,
                )
                lines.append("  }")
            else:
                out_coords = [f"c{axis}" for axis in range(g_count)]
                src_coords = [""] * g_count
                src_dims = [""] * g_count
                for out_axis, src_axis in enumerate(perm):
                    src_coords[src_axis] = out_coords[out_axis]
                    src_dims[src_axis] = g_vars[out_axis]
                src_idx = _flat_dims_coords_expr(src_coords, src_dims)
                lines.append(f"  if ({size}) {{")
                lines += g_decls
                lines += _emit_nested_loops(
                    g_vars,
                    out_coords,
                    [f"{out_ptr}[flat] = {names[src]}[{src_idx}];"],
                    base_indent="    ",
                    track_flat=True,
                    omp_parallel=True,
                    size_expr=size,
                )
                lines.append("  }")
    elif op == "broadcast":
        src = node.inputs[0]
        axes = tuple(node.attrs["axes"])
        rank = len(node.spec.indices)
        dims = [shape_spec.dimension_for_index(idx) for idx in node.spec.indices]
        if not axes:
            lines.append(
                f"  if ({size}) std::fill_n({out_ptr}, {size}, {names[src]}[0]);"
            )
        elif axes == tuple(range(len(axes))) and len(axes) < rank:
            outer_expr = _prod_expr(dims[: len(axes)], checked=True)
            inner_expr = _prod_expr(dims[len(axes) :], checked=True)
            lines += [
                f"  if ({size}) {{",
                f"    const std::size_t aot_outer = {outer_expr};",
                f"    const std::size_t aot_inner = {inner_expr};",
                "#ifdef _OPENMP",
                f"    const std::size_t aot_n = {size};",
                "#pragma omp parallel for schedule(static) if(aot_n >= 16384)",
                "#endif",
                "    for (std::size_t r = 0; r < aot_outer; ++r) {",
                f"      std::fill_n({out_ptr} + r * aot_inner, aot_inner, {names[src]}[r]);",
                "    }",
                "  }",
            ]
        elif axes == tuple(range(rank - len(axes), rank)) and len(axes) < rank:
            outer_expr = _prod_expr(dims[: rank - len(axes)], checked=True)
            inner_expr = _prod_expr(dims[rank - len(axes) :], checked=True)
            lines += [
                f"  if ({size}) {{",
                f"    const std::size_t aot_outer = {outer_expr};",
                f"    const std::size_t aot_inner = {inner_expr};",
                "#ifdef _OPENMP",
                f"    const std::size_t aot_n = {size};",
                "#pragma omp parallel for schedule(static) if(aot_n >= 16384)",
                "#endif",
                "    for (std::size_t r = 0; r < aot_outer; ++r) {",
                f"      std::copy_n({names[src]}, aot_inner, {out_ptr} + r * aot_inner);",
                "    }",
                "  }",
            ]
        else:
            coords = [f"c{axis}" for axis in range(rank)]
            src_idx = _flat_coords_expr([coords[a] for a in axes], src.spec, shape_spec)
            lines += _emit_nested_loops(
                dims,
                coords,
                [f"{out_ptr}[flat] = {names[src]}[{src_idx}];"],
                track_flat=True,
                omp_parallel=True,
                size_expr=size,
            )
    elif op == "reduce":
        src = node.inputs[0]
        reduced = set(node.attrs["axes"])
        src_rank = len(src.spec.indices)
        dims = [shape_spec.dimension_for_index(idx) for idx in src.spec.indices]
        red_sorted = sorted(reduced)
        kept_axes = [ax for ax in range(src_rank) if ax not in reduced]
        if not kept_axes:
            src_size = _spec_size(src.spec, shape_spec, checked=True)
            lines += [
                "  {",
                f"    const std::size_t aot_src_n = {src_size};",
                "    double aot_acc = 0.0;",
                "#ifdef _OPENMP",
                "#pragma omp parallel for reduction(+:aot_acc) if(aot_src_n >= 16384)",
                "#endif",
                "    for (std::size_t i = 0; i < aot_src_n; ++i) {",
                f"      aot_acc += {names[src]}[i];",
                "    }",
                f"    {out_ptr}[0] = aot_acc;",
                '    if (!std::isfinite(aot_acc)) throw std::runtime_error("nonfinite AOT reduce");',
                "  }",
            ]
        elif red_sorted == list(range(len(kept_axes), src_rank)):
            outer_expr = _prod_expr([dims[ax] for ax in kept_axes], checked=True)
            inner_expr = _prod_expr([dims[ax] for ax in red_sorted], checked=True)
            src_size = _spec_size(src.spec, shape_spec, checked=True)
            lines += [
                f"  if ({size}) {{",
                f"    const std::size_t aot_outer = {outer_expr};",
                f"    const std::size_t aot_inner = {inner_expr};",
                "    int aot_err = 0;",
                "#ifdef _OPENMP",
                f"    const std::size_t aot_src_n = {src_size};",
                "#pragma omp parallel for reduction(|:aot_err) schedule(static) if(aot_src_n >= 16384)",
                "#endif",
                "    for (std::size_t r = 0; r < aot_outer; ++r) {",
                f"      const double* const aot_row = {names[src]} + r * aot_inner;",
                "      double aot_acc = 0.0;",
                "      for (std::size_t c = 0; c < aot_inner; ++c) aot_acc += aot_row[c];",
                f"      {out_ptr}[r] = aot_acc;",
                "      if (!std::isfinite(aot_acc)) aot_err = 1;",
                "    }",
                '    if (aot_err) throw std::runtime_error("nonfinite AOT reduce");',
                "  }",
            ]
        elif red_sorted == list(range(len(red_sorted))):
            outer_expr = _prod_expr([dims[ax] for ax in red_sorted], checked=True)
            inner_expr = _prod_expr([dims[ax] for ax in kept_axes], checked=True)
            src_size = _spec_size(src.spec, shape_spec, checked=True)
            lines += [
                f"  if ({size}) {{",
                f"    const std::size_t aot_outer = {outer_expr};",
                f"    const std::size_t aot_inner = {inner_expr};",
                f"    std::fill_n({out_ptr}, aot_inner, 0.0);",
                "    if (aot_outer) {",
                "      const std::size_t aot_tiles = (aot_inner + 255U) >> 8U;",
                "#ifdef _OPENMP",
                f"      const std::size_t aot_src_n = {src_size};",
                "#pragma omp parallel for schedule(static) if(aot_src_n >= 16384 && aot_tiles > 1)",
                "#endif",
                "      for (std::size_t t = 0; t < aot_tiles; ++t) {",
                "        const std::size_t c0 = t << 8U;",
                "        const std::size_t c1 = (c0 + 256U < aot_inner) ? (c0 + 256U) : aot_inner;",
                "        for (std::size_t r = 0; r < aot_outer; ++r) {",
                f"          const double* const aot_row = {names[src]} + r * aot_inner;",
                "          for (std::size_t c = c0; c < c1; ++c) {",
                f"            {out_ptr}[c] += aot_row[c];",
                "          }",
                "        }",
                "      }",
                "    }",
                "    for (std::size_t i = 0; i < aot_inner; ++i) {",
                f'      if (!std::isfinite({out_ptr}[i])) throw std::runtime_error("nonfinite AOT reduce");',
                "    }",
                "  }",
            ]
        else:
            src_coords = [f"c{axis}" for axis in range(src_rank)]
            kept = [c for ax, c in enumerate(src_coords) if ax not in reduced]
            dst_idx = _flat_coords_expr(kept, node.spec, shape_spec)
            lines.append(f"  std::fill_n({out_ptr}, {size}, 0.0);")
            lines += _emit_nested_loops(
                dims,
                src_coords,
                [f"{out_ptr}[{dst_idx}] += {names[src]}[flat];"],
                track_flat=True,
            )
            lines += [
                f"  for (std::size_t i = 0; i < {size}; ++i) {{",
                f'    if (!std::isfinite({out_ptr}[i])) throw std::runtime_error("nonfinite AOT reduce");',
                "  }",
            ]
    elif op == "slice":
        src = node.inputs[0]
        ranges = node.attrs["ranges"]
        rank = len(node.spec.indices)
        if shape_spec.offset_for_slice is None:
            raise ValueError("slice lowering requires shape_spec.offset_for_slice")
        offsets = [
            shape_spec.offset_for_slice(src.spec.indices[ax], start, stop)
            for ax, (start, stop) in enumerate(ranges)
        ]
        dims = [shape_spec.dimension_for_index(idx) for idx in node.spec.indices]
        src_dims = [shape_spec.dimension_for_index(idx) for idx in src.spec.indices]
        suffix = 0
        for ax in reversed(range(rank)):
            if offsets[ax] == "0" and dims[ax] == src_dims[ax]:
                suffix += 1
            else:
                break
        if suffix == rank:
            lines.append(f"  if ({size}) std::copy_n({names[src]}, {size}, {out_ptr});")
        elif suffix > 0:
            outer_rank = rank - suffix
            slab_expr = _prod_expr(dims[outer_rank:], checked=True)
            vars_ = [f"c{axis}" for axis in range(outer_rank)]
            src_coords = [
                vars_[axis]
                if offsets[axis] == "0"
                else f"(({offsets[axis]}) + {vars_[axis]})"
                for axis in range(outer_rank)
            ]
            src_row = _flat_dims_coords_expr(src_coords, src_dims[:outer_rank])
            lines.append(f"  if ({size}) {{")
            lines.append(f"    const std::size_t aot_slab = {slab_expr};")
            lines += _emit_nested_loops(
                dims[:outer_rank],
                vars_,
                [
                    f"std::copy_n({names[src]} + ({src_row}) * aot_slab, aot_slab, {out_ptr} + flat * aot_slab);"
                ],
                base_indent="    ",
                track_flat=True,
                omp_parallel=True,
                size_expr=size,
            )
            lines.append("  }")
        else:
            vars_ = [f"c{axis}" for axis in range(rank)]
            src_coords = [
                vars_[axis]
                if offsets[axis] == "0"
                else f"(({offsets[axis]}) + {vars_[axis]})"
                for axis in range(rank)
            ]
            src_idx = _flat_coords_expr(src_coords, src.spec, shape_spec)
            lines += _emit_nested_loops(
                dims,
                vars_,
                [f"{out_ptr}[flat] = {names[src]}[{src_idx}];"],
                track_flat=True,
                omp_parallel=True,
                size_expr=size,
            )
    elif op == "scatter_add":
        src = node.inputs[0]
        axis = node.attrs["axis"]
        start = _contiguous_scatter_start(node)
        if start is None:
            raise ValueError(
                f"non-contiguous scatter_add positions {node.attrs['positions']!r} not supported in symbolic AOT"
            )
        offset_fn = shape_spec.offset_for_slice
        if start == 0:
            offset = "0"
        else:
            if offset_fn is None:
                raise ValueError(
                    "nonzero scatter_add offset requires shape_spec.offset_for_slice"
                )
            offset = offset_fn(
                node.spec.indices[axis], start, start + len(node.attrs["positions"])
            )
        rank = len(src.spec.indices)
        dims = [shape_spec.dimension_for_index(idx) for idx in src.spec.indices]
        dst_dims = [shape_spec.dimension_for_index(idx) for idx in node.spec.indices]
        src_size = _spec_size(src.spec, shape_spec, checked=True)
        lines.append(f"  std::fill_n({out_ptr}, {size}, 0.0);")
        if axis + 1 < rank:
            outer_rank = axis + 1
            slab_expr = _prod_expr(dims[outer_rank:], checked=True)
            vars_ = [f"c{ax}" for ax in range(outer_rank)]
            dst_coords = [
                f"(({offset}) + {vars_[ax]})"
                if (ax == axis and offset != "0")
                else vars_[ax]
                for ax in range(outer_rank)
            ]
            dst_row = _flat_dims_coords_expr(dst_coords, dst_dims[:outer_rank])
            lines.append(f"  if ({src_size}) {{")
            lines.append(f"    const std::size_t aot_slab = {slab_expr};")
            lines += _emit_nested_loops(
                dims[:outer_rank],
                vars_,
                [
                    f"std::copy_n({names[src]} + flat * aot_slab, aot_slab, {out_ptr} + ({dst_row}) * aot_slab);"
                ],
                base_indent="    ",
                track_flat=True,
                omp_parallel=True,
                size_expr=src_size,
            )
            lines.append("  }")
        else:
            vars_ = [f"c{ax}" for ax in range(rank)]
            dst_coords = [
                f"(({offset}) + {vars_[ax]})"
                if (ax == axis and offset != "0")
                else vars_[ax]
                for ax in range(rank)
            ]
            dst_idx = _flat_coords_expr(dst_coords, node.spec, shape_spec)
            lines += _emit_nested_loops(
                dims,
                vars_,
                [f"{out_ptr}[{dst_idx}] += {names[src]}[flat];"],
                track_flat=True,
            )
    elif op == "indexed_gather":
        src = node.inputs[0]
        axis = node.attrs["axis"]
        start = _contiguous_scatter_start(node)
        if start is None:
            raise ValueError(
                f"non-contiguous indexed_gather positions {node.attrs['positions']!r} not supported in symbolic AOT"
            )
        offset_fn = shape_spec.offset_for_slice
        if start == 0:
            offset = "0"
        else:
            if offset_fn is None:
                raise ValueError(
                    "nonzero indexed_gather offset requires shape_spec.offset_for_slice"
                )
            offset = offset_fn(
                src.spec.indices[axis], start, start + len(node.attrs["positions"])
            )
        rank = len(node.spec.indices)
        dims = [shape_spec.dimension_for_index(idx) for idx in node.spec.indices]
        src_dims = [shape_spec.dimension_for_index(idx) for idx in src.spec.indices]
        if axis + 1 < rank:
            outer_rank = axis + 1
            slab_expr = _prod_expr(dims[outer_rank:], checked=True)
            vars_ = [f"c{ax}" for ax in range(outer_rank)]
            src_coords = [
                f"(({offset}) + {vars_[ax]})"
                if (ax == axis and offset != "0")
                else vars_[ax]
                for ax in range(outer_rank)
            ]
            src_row = _flat_dims_coords_expr(src_coords, src_dims[:outer_rank])
            lines.append(f"  if ({size}) {{")
            lines.append(f"    const std::size_t aot_slab = {slab_expr};")
            lines += _emit_nested_loops(
                dims[:outer_rank],
                vars_,
                [
                    f"std::copy_n({names[src]} + ({src_row}) * aot_slab, aot_slab, {out_ptr} + flat * aot_slab);"
                ],
                base_indent="    ",
                track_flat=True,
                omp_parallel=True,
                size_expr=size,
            )
            lines.append("  }")
        else:
            vars_ = [f"c{ax}" for ax in range(rank)]
            src_coords = [
                f"(({offset}) + {vars_[ax]})"
                if (ax == axis and offset != "0")
                else vars_[ax]
                for ax in range(rank)
            ]
            src_idx = _flat_coords_expr(src_coords, src.spec, shape_spec)
            lines += _emit_nested_loops(
                dims,
                vars_,
                [f"{out_ptr}[flat] = {names[src]}[{src_idx}];"],
                track_flat=True,
                omp_parallel=True,
                size_expr=size,
            )
    elif op == "concat":
        axis = node.attrs["axis"]
        rank = len(node.spec.indices)
        lines.append("  {")
        lines.append("    std::size_t axis_offset = 0;")
        for src in node.inputs:
            src_axis_dim = shape_spec.dimension_for_index(src.spec.indices[axis])
            dims = [shape_spec.dimension_for_index(idx) for idx in src.spec.indices]
            vars_ = [f"c{ax}" for ax in range(rank)]
            dst_coords = [
                f"(axis_offset + {vars_[ax]})" if ax == axis else vars_[ax]
                for ax in range(rank)
            ]
            dst_idx = _flat_coords_expr(dst_coords, node.spec, shape_spec)
            lines += _emit_nested_loops(
                dims,
                vars_,
                [f"{out_ptr}[{dst_idx}] = {names[src]}[flat];"],
                base_indent="    ",
                track_flat=True,
            )
            lines.append(f"    axis_offset = checked_add(axis_offset, {src_axis_dim});")
        lines.append("  }")
    elif op == "einsum":
        recipe = _packed_gemm_recipe(node, shape_spec)
        if recipe is not None:
            a, b = (
                (names[node.inputs[1]], names[node.inputs[0]])
                if recipe.swapped
                else (names[node.inputs[0]], names[node.inputs[1]])
            )
            alpha_hex = (
                gemm_override.alpha_hex
                if gemm_override is not None
                else recipe.alpha_hex
            )
            beta_arg = (
                f", {gemm_override.beta_hex}" if gemm_override is not None else ""
            )
            lines.append(
                f"  run_row_major_gemm(gemm, {'true' if recipe.a_trans else 'false'}, "
                f"{'true' if recipe.b_trans else 'false'}, {recipe.batch_expr}, "
                f"{recipe.m_expr}, {recipe.n_expr}, {recipe.k_expr}, "
                f"{alpha_hex}, {a}, {b}, {out_ptr}{beta_arg});"
            )
        else:
            labels = node.attrs["labels"]
            output = tuple(node.attrs["output"])
            dims_map = _label_dims(node, shape_spec)
            reduced = [lbl for lbl in sorted(dims_map) if lbl not in output]
            out_dims = [dims_map[lbl] for lbl in output]
            out_vars = [f"l{lbl}" for lbl in output]
            factors = []
            for src, src_labels in zip(node.inputs, labels, strict=True):
                idx = _flat_coords_expr(
                    [f"l{lbl}" for lbl in src_labels], src.spec, shape_spec
                )
                factors.append(f"{names[src]}[{idx}]")
            body: list[str] = ["double sum = 0.0;"]
            body += _emit_nested_loops(
                [dims_map[lbl] for lbl in reduced],
                [f"l{lbl}" for lbl in reduced],
                [f"sum += {' * '.join(factors)};"],
                base_indent="",
                track_flat=False,
            )
            body.append(
                f"{out_ptr}[flat] = {_fraction_hex(node.attrs['coefficient'])} * sum;"
            )
            lines += _emit_nested_loops(
                out_dims,
                out_vars,
                body,
                track_flat=True,
                omp_parallel=bool(out_dims),
                size_expr=size,
            )
            lines += [
                f"  for (std::size_t i = 0; i < {size}; ++i) {{",
                f'    if (!std::isfinite({out_ptr}[i])) throw std::runtime_error("nonfinite AOT einsum");',
                "  }",
            ]
    elif op == "runtime_segment_sum":
        src, off = node.inputs
        axis = node.attrs["axis"]
        src_dims = [shape_spec.dimension_for_index(idx) for idx in src.spec.indices]
        dst_dims = [shape_spec.dimension_for_index(idx) for idx in node.spec.indices]
        outer_expr = _product_expr(src_dims[:axis])
        inner_expr = _product_expr(src_dims[axis + 1 :])
        src_axis_dim = src_dims[axis]
        num_seg = dst_dims[axis]
        lines += [
            "  {",
            f"    const std::size_t outer = {outer_expr};",
            f"    const std::size_t inner = {inner_expr};",
            f"    const std::size_t src_dim = {src_axis_dim};",
            f"    const std::size_t num_seg = {num_seg};",
            "    for (std::size_t g = 0; g < num_seg; ++g) {",
            f"      const std::int64_t seg_start = {names[off]}[g];",
            f"      const std::int64_t seg_stop = {names[off]}[g + 1];",
            '      if (seg_start < 0 || seg_stop < seg_start || static_cast<std::size_t>(seg_stop) > src_dim) throw std::invalid_argument("invalid AOT runtime_segment_sum offsets");',
            "    }",
            "    for (std::size_t o = 0; o < outer; ++o) {",
            "      for (std::size_t g = 0; g < num_seg; ++g) {",
            f"        const std::size_t seg_start = static_cast<std::size_t>({names[off]}[g]);",
            f"        const std::size_t seg_stop = static_cast<std::size_t>({names[off]}[g + 1]);",
            "        double* dst_row = " + out_ptr + " + (o * num_seg + g) * inner;",
            "        std::fill_n(dst_row, inner, 0.0);",
            "        for (std::size_t e = seg_start; e < seg_stop; ++e) {",
            f"          const double* src_row = {names[src]} + (o * src_dim + e) * inner;",
            "          for (std::size_t j = 0; j < inner; ++j) dst_row[j] += src_row[j];",
            "        }",
            "      }",
            "    }",
            "  }",
        ]
    elif op == "runtime_segment_broadcast":
        src, off = node.inputs
        axis = node.attrs["axis"]
        src_dims = [shape_spec.dimension_for_index(idx) for idx in src.spec.indices]
        dst_dims = [shape_spec.dimension_for_index(idx) for idx in node.spec.indices]
        outer_expr = _product_expr(dst_dims[:axis])
        inner_expr = _product_expr(dst_dims[axis + 1 :])
        dst_axis_dim = dst_dims[axis]
        num_seg = src_dims[axis]
        lines += [
            "  {",
            f"    const std::size_t outer = {outer_expr};",
            f"    const std::size_t inner = {inner_expr};",
            f"    const std::size_t dst_dim = {dst_axis_dim};",
            f"    const std::size_t num_seg = {num_seg};",
            "    for (std::size_t g = 0; g < num_seg; ++g) {",
            f"      const std::int64_t seg_start = {names[off]}[g];",
            f"      const std::int64_t seg_stop = {names[off]}[g + 1];",
            '      if (seg_start < 0 || seg_stop < seg_start || static_cast<std::size_t>(seg_stop) > dst_dim) throw std::invalid_argument("invalid AOT runtime_segment_broadcast offsets");',
            "    }",
            f"    std::fill_n({out_ptr}, {size}, 0.0);",
            "    for (std::size_t o = 0; o < outer; ++o) {",
            "      for (std::size_t g = 0; g < num_seg; ++g) {",
            f"        const std::size_t seg_start = static_cast<std::size_t>({names[off]}[g]);",
            f"        const std::size_t seg_stop = static_cast<std::size_t>({names[off]}[g + 1]);",
            f"        const double* src_row = {names[src]} + (o * num_seg + g) * inner;",
            "        for (std::size_t e = seg_start; e < seg_stop; ++e) {",
            "          double* dst_row = " + out_ptr + " + (o * dst_dim + e) * inner;",
            "          std::copy_n(src_row, inner, dst_row);",
            "        }",
            "      }",
            "    }",
            "  }",
        ]
    elif op == "grouped_einsum":
        lhs, rhs, off = node.inputs
        labels = node.attrs["labels"]
        output = tuple(node.attrs["output"])
        dims = _grouped_label_dims(node, shape_spec)
        reduced = [lbl for lbl in sorted(dims) if lbl not in output]
        num_groups = shape_spec.dimension_for_index(node.spec.indices[0])
        elem_dim = shape_spec.dimension_for_index(lhs.spec.indices[0])
        grecipe = _grouped_gemm_recipe(node, shape_spec)
        if grecipe is not None:
            # Dispatch GEMM-shaped grouped contractions to HostGemmFn (BLAS/DGEMM)
            # with optional OpenMP group-level parallelism.
            lines += [
                "  {",
                f"    const std::size_t aot_groups = {num_groups};",
                f"    const std::size_t aot_elems = {elem_dim};",
                f"    const std::size_t aot_m = {grecipe.m_expr};",
                f"    const std::size_t aot_k = {grecipe.k_expr};",
                f"    const std::size_t aot_n = {grecipe.n_expr};",
                "    for (std::size_t g = 0; g < aot_groups; ++g) {",
                f"      const std::int64_t seg_start = {names[off]}[g];",
                f"      const std::int64_t seg_stop = {names[off]}[g + 1];",
                '      if (seg_start < 0 || seg_stop < seg_start || static_cast<std::size_t>(seg_stop) > aot_elems) throw std::invalid_argument("invalid AOT grouped_einsum offsets");',
                "    }",
                "    const std::size_t aot_mk = checked_product({aot_m, aot_k});",
                "    const std::size_t aot_kn = checked_product({aot_k, aot_n});",
                "    const std::size_t aot_mn = checked_product({aot_m, aot_n});",
                "    const HostGemmFn aot_gemm = gemm ? gemm : &default_row_major_gemm;",
                f"    const std::size_t aot_lda = {'aot_m' if grecipe.a_trans else 'aot_k'};",
                f"    const std::size_t aot_ldb = {'aot_k' if grecipe.b_trans else 'aot_n'};",
                "#ifdef _OPENMP",
                "#pragma omp parallel for schedule(dynamic) if(aot_groups >= 4)",
                "#endif",
                "    for (std::size_t g = 0; g < aot_groups; ++g) {",
                f"      const std::size_t seg_start = static_cast<std::size_t>({names[off]}[g]);",
                f"      const std::size_t seg_stop = static_cast<std::size_t>({names[off]}[g + 1]);",
                f"      double* const dst_g = {out_ptr} + g * aot_mn;",
                "      if (seg_start == seg_stop || aot_k == 0) {",
                "        std::fill_n(dst_g, aot_mn, 0.0);",
                "      } else if (aot_m && aot_n) {",
                "        for (std::size_t e = seg_start; e < seg_stop; ++e) {",
                f"          aot_gemm({'true' if grecipe.a_trans else 'false'}, {'true' if grecipe.b_trans else 'false'}, aot_m, aot_n, aot_k, {grecipe.alpha_hex},",
                f"                   {names[lhs]} + e * aot_mk, aot_lda, {names[rhs]} + e * aot_kn, aot_ldb,",
                "                   (e == seg_start) ? 0.0 : 1.0, dst_g, aot_n);",
                "        }",
                "      }",
                "    }",
                f"    for (std::size_t i = 0; i < {size}; ++i) {{",
                f'      if (!std::isfinite({out_ptr}[i])) throw std::runtime_error("nonfinite AOT grouped_einsum");',
                "    }",
                "  }",
            ]
        else:
            lhs_idx = _flat_coords_expr(
                ["e", *(f"l{lbl}" for lbl in labels[0])], lhs.spec, shape_spec
            )
            rhs_idx = _flat_coords_expr(
                ["e", *(f"l{lbl}" for lbl in labels[1])], rhs.spec, shape_spec
            )
            lines += [
                "  {",
                f"    const std::size_t num_groups = {num_groups};",
                f"    const std::size_t elem_dim = {elem_dim};",
                "    for (std::size_t g = 0; g < num_groups; ++g) {",
                f"      const std::int64_t seg_start = {names[off]}[g];",
                f"      const std::int64_t seg_stop = {names[off]}[g + 1];",
                '      if (seg_start < 0 || seg_stop < seg_start || static_cast<std::size_t>(seg_stop) > elem_dim) throw std::invalid_argument("invalid AOT grouped_einsum offsets");',
                "    }",
                "    std::size_t flat = 0;",
                "    for (std::size_t g = 0; g < num_groups; ++g) {",
                f"      const std::size_t seg_start = static_cast<std::size_t>({names[off]}[g]);",
                f"      const std::size_t seg_stop = static_cast<std::size_t>({names[off]}[g + 1]);",
            ]
            indent = "      "
            for lbl in output:
                lines.append(
                    f"{indent}for (std::size_t l{lbl} = 0; l{lbl} < ({dims[lbl]}); ++l{lbl}) {{"
                )
                indent += "  "
            lines.append(f"{indent}double sum = 0.0;")
            lines.append(
                f"{indent}for (std::size_t e = seg_start; e < seg_stop; ++e) {{"
            )
            indent += "  "
            for lbl in reduced:
                lines.append(
                    f"{indent}for (std::size_t l{lbl} = 0; l{lbl} < ({dims[lbl]}); ++l{lbl}) {{"
                )
                indent += "  "
            lines.append(
                f"{indent}sum += {names[lhs]}[{lhs_idx}] * {names[rhs]}[{rhs_idx}];"
            )
            for _ in reduced:
                indent = indent[:-2]
                lines.append(f"{indent}}}")
            indent = indent[:-2]
            lines.append(f"{indent}}}")
            lines.append(
                f"{indent}{out_ptr}[flat++] = {_fraction_hex(node.attrs['coefficient'])} * sum;"
            )
            for _ in output:
                indent = indent[:-2]
                lines.append(f"{indent}}}")
            lines += ["    }", "  }"]
    else:
        raise ValueError(f"unsupported TensorIR op for runtime-shape AOT CPU: {op!r}")
    return lines


def _emit_cpu_program_body(
    program: Program,
    plan: _PreparedProgramPlan,
    out_struct: str,
    all_outputs: tuple[str, ...],
    shape_spec: RuntimeShapeSpec,
    *,
    indent: str = "",
) -> list[str]:
    nodes, fusion, arena = plan.nodes, plan.fusion, plan.arena
    absorbed = frozenset() if fusion is None else fusion.absorbed
    groups = {} if fusion is None else fusion.groups
    view_aliases = plan.view_aliases
    gemm_overrides = plan.gemm_overrides
    residual_adds = plan.residual_adds
    lines: list[str] = []
    inputs = _ordered_inputs(program)
    input_nodes = {n.attrs["name"]: n for n in program.live_nodes if n.op == "input"}
    for name in inputs:
        sz = _spec_size(input_nodes[name].spec, shape_spec, checked=True)
        lines.append(
            f'{indent}  if ({sz} && !inputs.{name}) throw std::invalid_argument("null AOT input {name}");'
        )
    if arena.slots:
        lines.append(f"{indent}  std::size_t arena_cursor = 0;")
    for slot, size_expr in enumerate(arena.sizes):
        lines += [
            f"{indent}  double* const s{slot} = arena + arena_cursor;",
            f"{indent}  arena_cursor = checked_add(arena_cursor, {size_expr});",
        ]
    names: dict[Node, str] = {}
    for idx, node in enumerate(nodes):
        if node.op == "input":
            names[node] = f"inputs.{node.attrs['name']}"
        elif node in absorbed:
            continue
        elif node in view_aliases:
            if node.op == "reshape":
                src = node.inputs[0]
                src_size = _spec_size(src.spec, shape_spec, checked=True)
                size = _spec_size(node.spec, shape_spec, checked=True)
                lines.append(
                    f'{indent}  if ({src_size} != {size}) throw std::invalid_argument("AOT reshape size mismatch");'
                )
            names[node] = names[view_aliases[node]]
        else:
            slot = arena.node_slots[idx]
            out_ptr = f"s{slot}"
            names[node] = out_ptr
            stmts = (
                _emit_cpu_fused_group(
                    groups[node],
                    out_ptr,
                    names,
                    shape_spec,
                    residual_add=residual_adds.get(node),
                )
                if node in groups
                else _emit_cpu_node(
                    node,
                    out_ptr,
                    names,
                    shape_spec,
                    gemm_override=gemm_overrides.get(node),
                    residual_add=residual_adds.get(node),
                )
            )
            for stmt in stmts:
                lines.append(indent + stmt)
    ret_fields = ", ".join(
        names[program.outputs[name]] if name in program.outputs else "nullptr"
        for name in all_outputs
    )
    lines.append(f"{indent}  return {out_struct}{{{ret_fields}}};")
    return lines


def _validate_aot_bundle(
    fn_list: tuple[RuntimeAotFunction, ...], shape_spec: RuntimeShapeSpec
) -> None:
    """Validate bundle-wide symbol uniqueness and specialization I/O shape parity."""
    seen_symbols: set[str] = set()
    for fn in fn_list:
        if fn.name in seen_symbols:
            raise ValueError(f"duplicate AOT symbol name {fn.name!r} in bundle")
        seen_symbols.add(fn.name)
        primary_inputs = {
            n.attrs["name"]: tuple(
                shape_spec.dimension_for_index(idx) for idx in n.spec.indices
            )
            for n in fn.program.live_nodes
            if n.op == "input"
        }
        primary_outputs = {
            name: tuple(shape_spec.dimension_for_index(idx) for idx in out.spec.indices)
            for name, out in fn.program.outputs.items()
        }
        for spec in fn.specializations:
            spec_sym = f"{fn.name}_{spec.suffix}"
            if spec_sym in seen_symbols:
                raise ValueError(
                    f"AOT specialization symbol {spec_sym!r} collides with another symbol in bundle"
                )
            seen_symbols.add(spec_sym)
            for node in spec.program.live_nodes:
                if node.op != "input":
                    continue
                in_name = node.attrs["name"]
                spec_shape = tuple(
                    shape_spec.dimension_for_index(idx) for idx in node.spec.indices
                )
                if spec_shape != primary_inputs[in_name]:
                    raise ValueError(
                        f"specialization {spec_sym!r} input {in_name!r} shape {spec_shape} "
                        f"differs from primary shape {primary_inputs[in_name]}"
                    )
            for out_name, out_node in spec.program.outputs.items():
                spec_shape = tuple(
                    shape_spec.dimension_for_index(idx) for idx in out_node.spec.indices
                )
                if spec_shape != primary_outputs[out_name]:
                    raise ValueError(
                        f"specialization {spec_sym!r} output {out_name!r} shape {spec_shape} "
                        f"differs from primary shape {primary_outputs[out_name]}"
                    )


def _partition_functions(
    fn_list: tuple[RuntimeAotFunction, ...], shard_count: int
) -> tuple[tuple[RuntimeAotFunction, ...], ...]:
    """Deterministically bin-pack AOT functions into ``shard_count`` balanced shards.

    Assigns heaviest functions (by total live TensorIR nodes across primary and
    specialized programs) to the least-loaded shard first, then restores
    declaration order within each shard.
    """
    if shard_count < 1:
        raise ValueError(f"shard_count must be >= 1, got {shard_count}")
    if shard_count > len(fn_list):
        raise ValueError(
            f"shard_count ({shard_count}) exceeds function count ({len(fn_list)})"
        )
    weights = [
        sum(len(prog.live_nodes) for prog in fn.all_programs()) for fn in fn_list
    ]
    order = sorted(range(len(fn_list)), key=lambda idx: (-weights[idx], idx))
    loads = [0] * shard_count
    buckets: list[list[int]] = [[] for _ in range(shard_count)]
    for idx in order:
        target = min(range(shard_count), key=lambda s: (loads[s], s))
        buckets[target].append(idx)
        loads[target] += weights[idx]
    return tuple(tuple(fn_list[i] for i in sorted(bucket)) for bucket in buckets)


def _emit_cpu_bundle_declarations(
    fn_list: tuple[RuntimeAotFunction, ...],
    shape_spec: RuntimeShapeSpec,
    *,
    namespace: str,
    banner: str,
    inline_bodies: bool,
    fuse_elementwise: bool = True,
    cross_size_reuse: bool = True,
) -> tuple[
    list[str],
    list[
        tuple[
            RuntimeAotFunction,
            str,
            str,
            tuple[str, ...],
            _PreparedProgramPlan,
            dict[str, _PreparedProgramPlan],
        ]
    ],
]:
    """Emit shared CPU AOT header declarations and precompute per-function arena plans."""
    header_lines = [
        f"// {banner}",
        "#pragma once",
        "#include <algorithm>",
    ]
    if inline_bodies:
        header_lines.append("#include <cmath>")
    header_lines += [
        "#include <cstddef>",
        "#include <cstdint>",
        "#include <initializer_list>",
        "#include <limits>",
        "#include <stdexcept>",
        *_common_preamble(
            namespace,
            include_scaled_bilinear=inline_bodies
            and any(
                node.op == "scaled_bilinear"
                for fn in fn_list
                for prog in fn.all_programs()
                for node in _execution_nodes(prog)
            ),
        ),
    ]
    if inline_bodies:
        header_lines += _emit_cpu_gemm_helper()
    else:
        header_lines += _emit_cpu_gemm_helper()[:4]

    emitted_structs: set[str] = set()
    prepared: list[
        tuple[
            RuntimeAotFunction,
            str,
            str,
            tuple[str, ...],
            _PreparedProgramPlan,
            dict[str, _PreparedProgramPlan],
        ]
    ] = []
    for fn in fn_list:
        in_struct = fn.inputs_struct or f"{fn.name}_Inputs"
        out_struct = fn.outputs_struct or f"{fn.name}_Outputs"
        outputs = tuple(fn.program.outputs)
        if in_struct not in emitted_structs:
            emitted_structs.add(in_struct)
            header_lines += [
                f"struct {in_struct} {{",
                *_input_field_decls(fn.program),
                "};",
            ]
        if out_struct not in emitted_structs:
            emitted_structs.add(out_struct)
            header_lines += [
                f"struct {out_struct} {{",
                *(f"  const double* {name}{{}};" for name in outputs),
                "};",
            ]
        main_plan = _plan_runtime_program(
            fn.program,
            shape_spec,
            fuse_elementwise=fuse_elementwise,
            cross_size_reuse=cross_size_reuse,
        )
        arena = main_plan.arena
        spec_plans: dict[str, _PreparedProgramPlan] = {}
        spec_arenas: dict[str, SymbolicArenaPlan] = {}
        for spec in fn.specializations:
            s_plan = _plan_runtime_program(
                spec.program,
                shape_spec,
                fuse_elementwise=fuse_elementwise,
                cross_size_reuse=cross_size_reuse,
            )
            spec_plans[spec.suffix] = s_plan
            spec_arenas[spec.suffix] = s_plan.arena
        header_lines.append(
            f'inline constexpr char k_{fn.name}_equation_hash[] = "{fn.program.logical_hash}";'
        )
        header_lines.append(
            f'inline constexpr char k_{fn.name}_arena_identity[] = "{arena.identity}";'
        )
        for spec in fn.specializations:
            s_arena = spec_arenas[spec.suffix]
            header_lines.append(
                f'inline constexpr char k_{fn.name}_{spec.suffix}_equation_hash[] = "{spec.program.logical_hash}";'
            )
            header_lines.append(
                f'inline constexpr char k_{fn.name}_{spec.suffix}_arena_identity[] = "{s_arena.identity}";'
            )
        header_lines += _emit_work_query(fn, shape_spec)
        header_lines += _emit_arena_query(fn, arena, spec_arenas, shape_spec)
        if not inline_bodies:
            header_lines += [
                f"{out_struct} run_{fn.name}_cpu({shape_spec.dim_params()},",
                f"    const {in_struct}& inputs, double* arena, std::size_t arena_elements,",
                "    HostGemmFn gemm = nullptr);",
            ]
        prepared.append((fn, in_struct, out_struct, outputs, main_plan, spec_plans))
    return header_lines, prepared


def _emit_cpu_function_definition(
    fn: RuntimeAotFunction,
    in_struct: str,
    out_struct: str,
    outputs: tuple[str, ...],
    main_plan: _PreparedProgramPlan,
    spec_plans: dict[str, _PreparedProgramPlan],
    shape_spec: RuntimeShapeSpec,
    *,
    inline_qual: bool,
) -> list[str]:
    prefix = "inline " if inline_qual else ""
    default_gemm = " = nullptr" if inline_qual else ""
    lines = [
        f"{prefix}{out_struct} run_{fn.name}_cpu({shape_spec.dim_params()},",
        f"    const {in_struct}& inputs, double* arena, std::size_t arena_elements,",
        f"    HostGemmFn gemm{default_gemm}) {{",
        "  (void)gemm;",
        *shape_spec.runtime_check_stmts(),
        *fn.runtime_check_stmts(),
        *shape_spec.derived_decls(),
        f"  const std::size_t required = {fn.name}_arena_elements({', '.join(shape_spec.dimensions)});",
        '  if (required && !arena) throw std::invalid_argument("null AOT arena");',
        '  if (arena_elements < required) throw std::length_error("AOT arena too small");',
    ]
    for spec in fn.specializations:
        s_plan = spec_plans[spec.suffix]
        lines.append(f"  if ({spec.condition}) {{")
        lines += _emit_cpu_program_body(
            spec.program,
            s_plan,
            out_struct,
            outputs,
            shape_spec,
            indent="  ",
        )
        lines.append("  }")
    lines += _emit_cpu_program_body(
        fn.program, main_plan, out_struct, outputs, shape_spec
    )
    lines.append("}")
    return lines


def emit_runtime_aot_cpu_split(
    functions: Iterable[RuntimeAotFunction],
    shape_spec: RuntimeShapeSpec,
    *,
    namespace: str,
    header_include: str,
    shard_count: int,
    banner: str = "Generated by generativeqc_compiler.tensor.runtime_aot; do not edit.",
    fuse_elementwise: bool = True,
    cross_size_reuse: bool = True,
) -> tuple[str, tuple[str, ...]]:
    """Emit a compact declaration header plus ``shard_count`` parallel CPU ``.cpp`` TUs."""
    fn_list = tuple(functions)
    if not fn_list:
        raise ValueError("at least one RuntimeAotFunction is required")
    _validate_aot_bundle(fn_list, shape_spec)
    header_lines, prepared = _emit_cpu_bundle_declarations(
        fn_list,
        shape_spec,
        namespace=namespace,
        banner=banner,
        inline_bodies=False,
        fuse_elementwise=fuse_elementwise,
        cross_size_reuse=cross_size_reuse,
    )
    header_lines.append(f"}}  // namespace {namespace}")
    prepared_by_name = {entry[0].name: entry for entry in prepared}
    shards: list[str] = []
    for shard_idx, shard_fns in enumerate(_partition_functions(fn_list, shard_count)):
        shard_has_scaled = any(
            node.op == "scaled_bilinear"
            for fn in shard_fns
            for prog in fn.all_programs()
            for node in _execution_nodes(prog)
        )
        src_lines = [
            f"// {banner} (CPU shard {shard_idx + 1}/{shard_count})",
            "#include <algorithm>",
            "#include <cmath>",
            f'#include "{header_include}"',
            f"namespace {namespace} {{",
            "namespace {",
        ]
        if shard_has_scaled:
            src_lines.append(_scaled_bilinear_cpu_helper())
        src_lines += _emit_cpu_gemm_helper()[4:]
        src_lines.append("}  // namespace")
        for fn in shard_fns:
            _, in_struct, out_struct, outputs, main_plan, spec_plans = prepared_by_name[
                fn.name
            ]
            src_lines += _emit_cpu_function_definition(
                fn,
                in_struct,
                out_struct,
                outputs,
                main_plan,
                spec_plans,
                shape_spec,
                inline_qual=False,
            )
        src_lines.append(f"}}  // namespace {namespace}")
        shards.append("\n".join(src_lines) + "\n")
    return "\n".join(header_lines) + "\n", tuple(shards)


def emit_runtime_aot_cpu(
    functions: Iterable[RuntimeAotFunction],
    shape_spec: RuntimeShapeSpec,
    *,
    namespace: str,
    banner: str = "Generated by generativeqc_compiler.tensor.runtime_aot; do not edit.",
    fuse_elementwise: bool = True,
    cross_size_reuse: bool = True,
) -> str:
    """Emit a self-contained dynamic-dimension FP64 C++ header with host BLAS GEMM."""
    fn_list = tuple(functions)
    if not fn_list:
        raise ValueError("at least one RuntimeAotFunction is required")
    _validate_aot_bundle(fn_list, shape_spec)
    has_scaled = any(
        node.op == "scaled_bilinear"
        for fn in fn_list
        for prog in fn.all_programs()
        for node in _execution_nodes(prog)
    )
    lines = [
        f"// {banner}",
        "#pragma once",
        "#include <algorithm>",
        "#include <cmath>",
        "#include <cstddef>",
        "#include <cstdint>",
        "#include <initializer_list>",
        "#include <limits>",
        "#include <stdexcept>",
        *_common_preamble(namespace, include_scaled_bilinear=has_scaled),
        *_emit_cpu_gemm_helper(),
    ]
    emitted_structs: set[str] = set()
    for fn in fn_list:
        in_struct = fn.inputs_struct or f"{fn.name}_Inputs"
        out_struct = fn.outputs_struct or f"{fn.name}_Outputs"
        outputs = tuple(fn.program.outputs)
        if in_struct not in emitted_structs:
            emitted_structs.add(in_struct)
            lines += [
                f"struct {in_struct} {{",
                *_input_field_decls(fn.program),
                "};",
            ]
        if out_struct not in emitted_structs:
            emitted_structs.add(out_struct)
            lines += [
                f"struct {out_struct} {{",
                *(f"  const double* {name}{{}};" for name in outputs),
                "};",
            ]
        main_plan = _plan_runtime_program(
            fn.program,
            shape_spec,
            fuse_elementwise=fuse_elementwise,
            cross_size_reuse=cross_size_reuse,
        )
        arena = main_plan.arena
        spec_plans: dict[str, _PreparedProgramPlan] = {}
        spec_arenas: dict[str, SymbolicArenaPlan] = {}
        for spec in fn.specializations:
            s_plan = _plan_runtime_program(
                spec.program,
                shape_spec,
                fuse_elementwise=fuse_elementwise,
                cross_size_reuse=cross_size_reuse,
            )
            spec_plans[spec.suffix] = s_plan
            spec_arenas[spec.suffix] = s_plan.arena
        lines.append(
            f'inline constexpr char k_{fn.name}_equation_hash[] = "{fn.program.logical_hash}";'
        )
        lines.append(
            f'inline constexpr char k_{fn.name}_arena_identity[] = "{arena.identity}";'
        )
        for spec in fn.specializations:
            s_arena = spec_arenas[spec.suffix]
            lines.append(
                f'inline constexpr char k_{fn.name}_{spec.suffix}_equation_hash[] = "{spec.program.logical_hash}";'
            )
            lines.append(
                f'inline constexpr char k_{fn.name}_{spec.suffix}_arena_identity[] = "{s_arena.identity}";'
            )
        lines += _emit_work_query(fn, shape_spec)
        lines += _emit_arena_query(fn, arena, spec_arenas, shape_spec)
        lines += _emit_cpu_function_definition(
            fn,
            in_struct,
            out_struct,
            outputs,
            main_plan,
            spec_plans,
            shape_spec,
            inline_qual=True,
        )
    lines.append(f"}}  // namespace {namespace}")
    return "\n".join(lines) + "\n"


def _emit_cuda_helpers(*, include_scaled_bilinear: bool) -> list[str]:
    lines = [
        "inline int cuda_checked_int(std::size_t v) {",
        '  if (v > static_cast<std::size_t>(std::numeric_limits<int>::max())) throw std::length_error("cuBLAS dimension exceeds int");',
        "  return static_cast<int>(v);",
        "}",
        "inline unsigned cuda_grid(std::size_t n) {",
        "  return n ? static_cast<unsigned>((n + 255U) / 256U) : 0U;",
        "}",
        "inline unsigned cuda_reduce_grid(std::size_t n) {",
        "  if (!n) return 0U;",
        "  const std::size_t blocks = (n + 1023U) / 1024U;",
        "  return static_cast<unsigned>(blocks > 512U ? 512U : blocks);",
        "}",
        "__device__ __forceinline__ double block_reduce_sum_256(double val) {",
        "  for (int offset = 16; offset > 0; offset >>= 1) {",
        "    val += __shfl_down_sync(0xffffffffU, val, offset);",
        "  }",
        "  __shared__ double warp_sums[8];",
        "  const unsigned lane = threadIdx.x & 31U;",
        "  const unsigned warp = threadIdx.x >> 5U;",
        "  if (lane == 0U) warp_sums[warp] = val;",
        "  __syncthreads();",
        "  val = (threadIdx.x < 8U) ? warp_sums[lane] : 0.0;",
        "  if (warp == 0U) {",
        "    for (int offset = 4; offset > 0; offset >>= 1) {",
        "      val += __shfl_down_sync(0xffffffffU, val, offset);",
        "    }",
        "  }",
        "  return val;",
        "}",
        "static __global__ void reduce_sum_all_kernel(const double* a0, double* out, std::size_t aot_n) {",
        "  double sum = 0.0;",
        "  const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
        "  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;",
        "  for (std::size_t i = tid; i < aot_n; i += stride) sum += a0[i];",
        "  const double block_sum = block_reduce_sum_256(sum);",
        "  if (threadIdx.x == 0U) atomicAdd(out, block_sum);",
        "}",
        "static __global__ void fill_value_kernel(double* out, std::size_t n, double val) {",
        "  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
        "  if (i < n) out[i] = val;",
        "}",
        "static __global__ void identity_matrix_kernel(double* out, std::size_t n) {",
        "  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
        "  if (idx < n * n) out[idx] = (idx / n == idx % n) ? 1.0 : 0.0;",
        "}",
        "static __global__ void audit_finite_kernel(const double* data, std::size_t n, int* flag) {",
        "  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
        "  if (i < n && !isfinite(data[i])) atomicExch(flag, 1);",
        "}",
        "static __global__ void fill_from_scalar_kernel(const double* __restrict__ src, double* __restrict__ dst, std::size_t n) {",
        "  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
        "  if (i < n) dst[i] = src[0];",
        "}",
        "static __global__ void broadcast_leading_kernel(const double* __restrict__ src, double* __restrict__ dst, std::size_t n, std::size_t repeat_inner) {",
        "  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
        "  if (i < n) dst[i] = src[i / repeat_inner];",
        "}",
        "static __global__ void broadcast_trailing_kernel(const double* __restrict__ src, double* __restrict__ dst, std::size_t n, std::size_t inner) {",
        "  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
        "  if (i < n) dst[i] = src[i % inner];",
        "}",
        "// Coalesced 32x32 padded shared-memory batched transpose: (batch, rows, cols) -> (batch, cols, rows).",
        "static __global__ void transpose_32x32_batched_kernel(",
        "    const double* __restrict__ src, double* __restrict__ dst,",
        "    std::size_t batch, std::size_t rows, std::size_t cols) {",
        "  __shared__ double tile[32][33];",
        "  const std::size_t tiles_r = (rows + 31U) >> 5U;",
        "  const std::size_t tiles_c = (cols + 31U) >> 5U;",
        "  const std::size_t tiles_rc = tiles_r * tiles_c;",
        "  const std::size_t total_tiles = batch * tiles_rc;",
        "  const std::size_t rc = rows * cols;",
        "  const unsigned tx = threadIdx.x;",
        "  const unsigned ty = threadIdx.y;",
        "  for (std::size_t t = blockIdx.x; t < total_tiles; t += gridDim.x) {",
        "    std::size_t b, tr, tc;",
        "    if (total_tiles <= 0xffff0000U) {",
        "      const unsigned t32 = static_cast<unsigned>(t);",
        "      const unsigned trc32 = static_cast<unsigned>(tiles_rc);",
        "      const unsigned tc32 = static_cast<unsigned>(tiles_c);",
        "      const unsigned b32 = t32 / trc32;",
        "      const unsigned rem32 = t32 - b32 * trc32;",
        "      const unsigned r32 = rem32 / tc32;",
        "      b = b32; tr = r32; tc = rem32 - r32 * tc32;",
        "    } else {",
        "      b = t / tiles_rc;",
        "      const std::size_t rem = t - b * tiles_rc;",
        "      tr = rem / tiles_c;",
        "      tc = rem - tr * tiles_c;",
        "    }",
        "    const std::size_t base = b * rc;",
        "    const std::size_t in_col = (tc << 5U) + tx;",
        "    const std::size_t in_row0 = (tr << 5U) + ty;",
        "    if (in_col < cols) {",
        "      #pragma unroll",
        "      for (unsigned k = 0U; k < 32U; k += 8U) {",
        "        const std::size_t r = in_row0 + k;",
        "        if (r < rows) tile[ty + k][tx] = src[base + r * cols + in_col];",
        "      }",
        "    }",
        "    __syncthreads();",
        "    const std::size_t out_col = (tr << 5U) + tx;",
        "    const std::size_t out_row0 = (tc << 5U) + ty;",
        "    if (out_col < rows) {",
        "      #pragma unroll",
        "      for (unsigned k = 0U; k < 32U; k += 8U) {",
        "        const std::size_t c = out_row0 + k;",
        "        if (c < cols) dst[base + c * rows + out_col] = tile[tx][ty + k];",
        "      }",
        "    }",
        "    __syncthreads();",
        "  }",
        "}",
        "// Warp-per-row coalesced reduction over trailing contiguous axes: (outer, inner) -> (outer).",
        "static __global__ void reduce_trailing_sum_kernel(",
        "    const double* __restrict__ src, double* __restrict__ dst,",
        "    std::size_t outer, std::size_t inner) {",
        "  const unsigned lane = threadIdx.x & 31U;",
        "  const std::size_t warp_id = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5U;",
        "  const std::size_t total_warps = (static_cast<std::size_t>(gridDim.x) * blockDim.x) >> 5U;",
        "  for (std::size_t row = warp_id; row < outer; row += total_warps) {",
        "    const double* __restrict__ row_ptr = src + row * inner;",
        "    double sum = 0.0;",
        "    for (std::size_t c = lane; c < inner; c += 32U) sum += row_ptr[c];",
        "    #pragma unroll",
        "    for (int offset = 16; offset > 0; offset >>= 1) {",
        "      sum += __shfl_down_sync(0xffffffffU, sum, offset);",
        "    }",
        "    if (lane == 0U) dst[row] = sum;",
        "  }",
        "}",
        "// Block-per-row coalesced reduction over large trailing axes: (outer, inner) -> (outer).",
        "static __global__ void reduce_trailing_block_sum_kernel(",
        "    const double* __restrict__ src, double* __restrict__ dst,",
        "    std::size_t outer, std::size_t inner) {",
        "  for (std::size_t row = blockIdx.x; row < outer; row += gridDim.x) {",
        "    const double* __restrict__ row_ptr = src + row * inner;",
        "    double sum = 0.0;",
        "    for (std::size_t c = threadIdx.x; c < inner; c += 256U) sum += row_ptr[c];",
        "    const double block_sum = block_reduce_sum_256(sum);",
        "    if (threadIdx.x == 0U) dst[row] = block_sum;",
        "    // Synchronize before the next grid-stride iteration reuses block_reduce_sum_256's shared warp_sums.",
        "    __syncthreads();",
        "  }",
        "}",
        "// Coalesced reduction over leading contiguous axes: (outer, inner) -> (inner).",
        "static __global__ void reduce_leading_sum_kernel(",
        "    const double* __restrict__ src, double* __restrict__ dst,",
        "    std::size_t outer, std::size_t inner) {",
        "  const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
        "  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;",
        "  for (std::size_t col = tid; col < inner; col += stride) {",
        "    double sum = 0.0;",
        "    for (std::size_t r = 0; r < outer; ++r) sum += src[r * inner + col];",
        "    dst[col] = sum;",
        "  }",
        "}",
        "// 2D split-K coalesced reduction over large leading axes when inner is narrow.",
        "static __global__ void reduce_leading_split_sum_kernel(",
        "    const double* __restrict__ src, double* __restrict__ dst,",
        "    std::size_t outer, std::size_t inner) {",
        "  const std::size_t col = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
        "  if (col >= inner) return;",
        "  const std::size_t chunk = (outer + gridDim.y - 1U) / gridDim.y;",
        "  const std::size_t r_begin = static_cast<std::size_t>(blockIdx.y) * chunk;",
        "  const std::size_t r_end = (r_begin < outer && outer - r_begin > chunk) ? (r_begin + chunk) : outer;",
        "  double sum = 0.0;",
        "  for (std::size_t r = r_begin; r < r_end; ++r) sum += src[r * inner + col];",
        "  if (r_begin < r_end) atomicAdd(dst + col, sum);",
        "}",
        "inline void check_cuda_call(cudaError_t status, const char* msg) {",
        "  if (status != cudaSuccess) throw std::runtime_error(msg);",
        "}",
        "inline void launch_cuda_batched_transpose(const double* src, double* dst,",
        "                                          std::size_t batch, std::size_t rows, std::size_t cols,",
        "                                          cudaStream_t stream) {",
        "  if (batch == 0 || rows == 0 || cols == 0) return;",
        "  const std::size_t tiles_r = (rows + 31U) >> 5U;",
        "  const std::size_t tiles_c = (cols + 31U) >> 5U;",
        "  const std::size_t total_tiles = batch * tiles_r * tiles_c;",
        "  const unsigned blocks = static_cast<unsigned>(total_tiles > 65535U ? 65535U : total_tiles);",
        "  transpose_32x32_batched_kernel<<<blocks, dim3(32, 8), 0, stream>>>(src, dst, batch, rows, cols);",
        '  check_cuda_call(cudaGetLastError(), "AOT CUDA transpose");',
        "}",
        "inline void launch_cuda_reduce_trailing(const double* src, double* dst,",
        "                                        std::size_t outer, std::size_t inner, cudaStream_t stream) {",
        "  if (outer == 0) return;",
        "  if (outer < 2048U && inner >= 1024U) {",
        "    const unsigned blocks = static_cast<unsigned>(outer);",
        "    reduce_trailing_block_sum_kernel<<<blocks, 256, 0, stream>>>(src, dst, outer, inner);",
        "  } else {",
        "    const std::size_t needed_blocks = (outer + 7U) >> 3U;",
        "    const unsigned blocks = static_cast<unsigned>(needed_blocks > 65535U ? 65535U : needed_blocks);",
        "    reduce_trailing_sum_kernel<<<blocks, 256, 0, stream>>>(src, dst, outer, inner);",
        "  }",
        '  check_cuda_call(cudaGetLastError(), "AOT CUDA reduce");',
        "}",
        "inline void launch_cuda_reduce_leading(const double* src, double* dst,",
        "                                       std::size_t outer, std::size_t inner, cudaStream_t stream) {",
        "  if (inner == 0) return;",
        "  if (inner < 4096U && outer >= 128U) {",
        '    check_cuda_call(cudaMemsetAsync(dst, 0, inner * sizeof(double), stream), "AOT CUDA reduce zero");',
        "    const unsigned blocks_c = static_cast<unsigned>((inner + 255U) >> 8U);",
        "    const std::size_t max_r = (outer + 31U) >> 5U;",
        "    const std::size_t target_r = (256U + blocks_c - 1U) / blocks_c;",
        "    const std::size_t chosen_r = max_r < target_r ? max_r : target_r;",
        "    const unsigned blocks_r = static_cast<unsigned>(chosen_r > 65535U ? 65535U : (chosen_r ? chosen_r : 1U));",
        "    reduce_leading_split_sum_kernel<<<dim3(blocks_c, blocks_r), 256, 0, stream>>>(src, dst, outer, inner);",
        "  } else {",
        "    const std::size_t needed_blocks = (inner + 255U) >> 8U;",
        "    const unsigned blocks = static_cast<unsigned>(needed_blocks > 65535U ? 65535U : needed_blocks);",
        "    reduce_leading_sum_kernel<<<blocks, 256, 0, stream>>>(src, dst, outer, inner);",
        "  }",
        '  check_cuda_call(cudaGetLastError(), "AOT CUDA reduce");',
        "}",
        "static __global__ void scale_inplace_kernel(double* out, std::size_t n, double factor) {",
        "  const std::size_t flat = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
        "  if (flat < n) out[flat] *= factor;",
        "}",
        "inline void check_cublas_call(cublasStatus_t status, const char* msg) {",
        "  if (status != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(msg);",
        "}",
        "inline void run_cuda_row_major_gemm(cublasHandle_t handle, cudaStream_t stream,",
        "                                    generativeqc::tensor::detail::CublasExecutionScope& cublas_scope,",
        "                                    bool trans_a, bool trans_b,",
        "                                    std::size_t batch, std::size_t m, std::size_t n, std::size_t k,",
        "                                    double alpha, const double* a, const double* b, double* c,",
        "                                    double beta = 0.0) {",
        "  if (batch == 0 || m == 0 || n == 0) return;",
        "  const std::size_t total = checked_product({batch, m, n});",
        "  if (k == 0) {",
        "    if (beta == 0.0) {",
        "      fill_value_kernel<<<cuda_grid(total), 256, 0, stream>>>(c, total, 0.0);",
        '      check_cuda_call(cudaGetLastError(), "AOT CUDA zero-k fill");',
        "    } else if (beta != 1.0) {",
        "      scale_inplace_kernel<<<cuda_grid(total), 256, 0, stream>>>(c, total, beta);",
        '      check_cuda_call(cudaGetLastError(), "AOT CUDA zero-k scale");',
        "    }",
        "    return;",
        "  }",
        "  const cublasOperation_t op_b = trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;",
        "  const cublasOperation_t op_a = trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;",
        "  const int cu_m = cuda_checked_int(n);",
        "  const int cu_n = cuda_checked_int(m);",
        "  const int cu_k = cuda_checked_int(k);",
        "  const int ldb = cuda_checked_int(trans_b ? k : n);",
        "  const int lda = cuda_checked_int(trans_a ? m : k);",
        "  const int ldc = cu_m;",
        "  // Acquire the handle mutex and validate host pointer mode / stream binding",
        "  // at most once per AOT function invocation instead of per-GEMM.",
        "  cublas_scope.acquire(handle, stream);",
        "  if (batch == 1) {",
        "    check_cublas_call(cublasDgemm(handle, op_b, op_a, cu_m, cu_n, cu_k,",
        '                                  &alpha, b, ldb, a, lda, &beta, c, ldc), "cuBLAS Dgemm");',
        "  } else {",
        "    const long long stride_b = static_cast<long long>(checked_product({k, n}));",
        "    const long long stride_a = static_cast<long long>(checked_product({m, k}));",
        "    const long long stride_c = static_cast<long long>(checked_product({m, n}));",
        "    check_cublas_call(cublasDgemmStridedBatched(",
        "        handle, op_b, op_a, cu_m, cu_n, cu_k, &alpha, b, ldb, stride_b,",
        '        a, lda, stride_a, &beta, c, ldc, stride_c, cuda_checked_int(batch)), "cuBLAS strided batched Dgemm");',
        "  }",
        "}",
    ]
    if include_scaled_bilinear:
        lines.append(
            r"""__device__ inline double finite(double value, int* error, int node) {
  if (!isfinite(value)) { if (*error == 0) *error = -(node + 1); return NAN; }
  return value;
}"""
        )
        lines.append(emit_scaled_bilinear("aot_", dtype="float64", atomic_error=False))
        lines.append(
            r"""__device__ __forceinline__ bool generated_scaled_bilinear_device(
    double a, double b, double c, double d, double e, double f, double& out) {
  int err = 0;
  out = aot_scaled_bilinear(a, b, c, d, e, f, &err, 0);
  return err == 0 && isfinite(out);
}"""
        )
    return lines


def _emit_cuda_node(
    node: Node,
    node_idx: int,
    fn_name: str,
    out_ptr: str,
    names: dict[Node, str],
    shape_spec: RuntimeShapeSpec,
    kernels: list[str],
    *,
    gemm_override: _GemmAccumOverride | None = None,
    residual_add: _ResidualAddPlan | None = None,
) -> list[str]:
    size = _spec_size(node.spec, shape_spec, checked=True)
    dim_params = shape_spec.all_dim_params()
    dim_args = shape_spec.all_dim_args()
    kname = f"{fn_name}_k{node_idx}"
    op = node.op
    if op == "constant":
        kind, value = _classify_constant(node)
        if kind in ("scalar", "uniform"):
            return [
                f'  if ({size}) {{ fill_value_kernel<<<cuda_grid({size}), 256, 0, stream>>>({out_ptr}, {size}, {float(value).hex()}); check_cuda_call(cudaGetLastError(), "AOT CUDA const"); }}'
            ]
        if kind == "identity":
            n = shape_spec.dimension_for_index(node.spec.indices[0])
            return [
                f'  if ({n}) {{ identity_matrix_kernel<<<cuda_grid(checked_product({{{n}, {n}}})), 256, 0, stream>>>({out_ptr}, {n}); check_cuda_call(cudaGetLastError(), "AOT CUDA eye"); }}'
            ]
    if op == "reshape":
        src = node.inputs[0]
        src_size = _spec_size(src.spec, shape_spec, checked=True)
        return [
            f'  if ({src_size} != {size}) throw std::invalid_argument("AOT CUDA reshape mismatch");',
            f'  if ({size}) check_cuda_call(cudaMemcpyAsync({out_ptr}, {names[src]}, ({size}) * sizeof(double), cudaMemcpyDeviceToDevice, stream), "AOT CUDA reshape copy");',
        ]
    if op == "einsum":
        recipe = _packed_gemm_recipe(node, shape_spec)
        if recipe is not None:
            a, b = (
                (names[node.inputs[1]], names[node.inputs[0]])
                if recipe.swapped
                else (names[node.inputs[0]], names[node.inputs[1]])
            )
            alpha_hex = (
                gemm_override.alpha_hex
                if gemm_override is not None
                else recipe.alpha_hex
            )
            beta_arg = (
                f", {gemm_override.beta_hex}" if gemm_override is not None else ""
            )
            return [
                (
                    f"  run_cuda_row_major_gemm(handle, stream, cublas_scope, {'true' if recipe.a_trans else 'false'}, "
                    f"{'true' if recipe.b_trans else 'false'}, {recipe.batch_expr}, "
                    f"{recipe.m_expr}, {recipe.n_expr}, {recipe.k_expr}, "
                    f"{alpha_hex}, {a}, {b}, {out_ptr}{beta_arg});"
                )
            ]

    # General CUDA kernel emission for elementwise / structural / non-GEMM ops.
    if op == "add" and residual_add is not None:
        if not residual_add.terms:
            return []
        res_inputs = tuple(src for src, _ in residual_add.terms)
        res_in_params = ", ".join(f"const double* a{i}" for i in range(len(res_inputs)))
        res_in_args = ", ".join(names[src] for src in res_inputs)
        res_sig_inputs = (res_in_params + ", ") if res_in_params else ""
        res_call_inputs = (res_in_args + ", ") if res_in_args else ""
        terms = [
            "out[flat]",
            *(
                f"{_fraction_hex(coeff)} * a{i}[flat]"
                for i, (_, coeff) in enumerate(residual_add.terms)
            ),
        ]
        kernels.append(
            "\n".join(
                [
                    f"static __global__ void {kname}({res_sig_inputs}double* out, std::size_t n) {{",
                    "  const std::size_t flat = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
                    "  if (flat < n) out[flat] = " + " + ".join(terms) + ";",
                    "}",
                ]
            )
        )
        return [
            f'  if ({size}) {{ {kname}<<<cuda_grid({size}), 256, 0, stream>>>({res_call_inputs}{out_ptr}, {size}); check_cuda_call(cudaGetLastError(), "AOT CUDA add"); }}'
        ]
    in_params = ", ".join(
        f"{'const std::int64_t*' if src.spec.dtype == 'int64' else 'const double*'} a{i}"
        for i, src in enumerate(node.inputs)
    )
    in_args = ", ".join(names[src] for src in node.inputs)
    sig_inputs = (in_params + ", ") if in_params else ""
    call_inputs = (in_args + ", ") if in_args else ""

    if op == "add":
        terms = [
            f"{_fraction_hex(coeff)} * a{i}[flat]"
            for i, coeff in enumerate(node.attrs["coefficients"])
        ]
        kernels.append(
            "\n".join(
                [
                    f"static __global__ void {kname}({sig_inputs}double* out, std::size_t n) {{",
                    "  const std::size_t flat = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
                    "  if (flat < n) out[flat] = " + " + ".join(terms) + ";",
                    "}",
                ]
            )
        )
        return [
            f'  if ({size}) {{ {kname}<<<cuda_grid({size}), 256, 0, stream>>>({call_inputs}{out_ptr}, {size}); check_cuda_call(cudaGetLastError(), "AOT CUDA add"); }}'
        ]
    if op == "multiply":
        kernels.append(
            "\n".join(
                [
                    f"static __global__ void {kname}(const double* a0, const double* a1, double* out, std::size_t n) {{",
                    "  const std::size_t flat = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
                    "  if (flat < n) out[flat] = a0[flat] * a1[flat];",
                    "}",
                ]
            )
        )
        return [
            f'  if ({size}) {{ {kname}<<<cuda_grid({size}), 256, 0, stream>>>({call_inputs}{out_ptr}, {size}); check_cuda_call(cudaGetLastError(), "AOT CUDA multiply"); }}'
        ]
    if op == "divide":
        kernels.append(
            "\n".join(
                [
                    f"static __global__ void {kname}(const double* a0, const double* a1, double* out, std::size_t n) {{",
                    "  const std::size_t flat = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
                    "  if (flat < n) { const double d = a1[flat]; out[flat] = (d == 0.0) ? NAN : (a0[flat] / d); }",
                    "}",
                ]
            )
        )
        return [
            f'  if ({size}) {{ {kname}<<<cuda_grid({size}), 256, 0, stream>>>({call_inputs}{out_ptr}, {size}); check_cuda_call(cudaGetLastError(), "AOT CUDA divide"); }}'
        ]
    if op == "stop_gradient":
        return [
            f'  if ({size}) {{ check_cuda_call(cudaMemcpyAsync({out_ptr}, {names[node.inputs[0]]}, ({size}) * sizeof(double), cudaMemcpyDeviceToDevice, stream), "AOT CUDA stop_gradient"); }}'
        ]
    if op == "power":
        setup, expr = _lower_aot_power(
            "b", node.attrs["exponent"], cuda=True, prefix="aot_pw"
        )
        kernels.append(
            "\n".join(
                [
                    f"static __global__ void {kname}(const double* a0, double* out, std::size_t n) {{",
                    "  const std::size_t flat = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
                    "  if (flat < n) {",
                    "    const double b = a0[flat];",
                    "    if (b > 0.0 && isfinite(b)) {",
                    *(f"      {stmt}" for stmt in setup),
                    f"      out[flat] = {expr};",
                    "    } else {",
                    "      out[flat] = NAN;",
                    "    }",
                    "  }",
                    "}",
                ]
            )
        )
        return [
            f'  if ({size}) {{ {kname}<<<cuda_grid({size}), 256, 0, stream>>>({call_inputs}{out_ptr}, {size}); check_cuda_call(cudaGetLastError(), "AOT CUDA power"); }}'
        ]
    if op in ("sqrt", "exp", "log"):
        cond = (
            "x >= 0.0" if op == "sqrt" else "x > 0.0" if op == "log" else "isfinite(x)"
        )
        kernels.append(
            "\n".join(
                [
                    f"static __global__ void {kname}(const double* a0, double* out, std::size_t n) {{",
                    "  const std::size_t flat = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
                    f"  if (flat < n) {{ const double x = a0[flat]; out[flat] = ({cond}) ? {op}(x) : NAN; }}",
                    "}",
                ]
            )
        )
        return [
            f'  if ({size}) {{ {kname}<<<cuda_grid({size}), 256, 0, stream>>>({call_inputs}{out_ptr}, {size}); check_cuda_call(cudaGetLastError(), "AOT CUDA {op}"); }}'
        ]
    if op == "scaled_bilinear":
        arg_list = ", ".join(f"a{i}[flat]" for i in range(len(node.inputs)))
        kernels.append(
            "\n".join(
                [
                    f"static __global__ void {kname}({sig_inputs}double* out, std::size_t n) {{",
                    "  const std::size_t flat = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
                    "  if (flat < n) {",
                    "    double v = 0.0;",
                    f"    out[flat] = generated_scaled_bilinear_device({arg_list}, v) ? v : NAN;",
                    "  }",
                    "}",
                ]
            )
        )
        return [
            f'  if ({size}) {{ {kname}<<<cuda_grid({size}), 256, 0, stream>>>({call_inputs}{out_ptr}, {size}); check_cuda_call(cudaGetLastError(), "AOT CUDA scaled_bilinear"); }}'
        ]
    if op == "transpose":
        src = node.inputs[0]
        axes = tuple(node.attrs["axes"])
        dims = [shape_spec.dimension_for_index(idx) for idx in node.spec.indices]
        group_dims, perm = _coalesce_symbolic_transpose(dims, axes)
        g_count = len(perm)
        if g_count <= 1:
            return [
                f'  if ({size}) check_cuda_call(cudaMemcpyAsync({out_ptr}, {names[src]}, ({size}) * sizeof(double), cudaMemcpyDeviceToDevice, stream), "AOT CUDA transpose copy");'
            ]
        if perm == [1, 0]:
            return [
                f"  if ({size}) {{ launch_cuda_batched_transpose({names[src]}, {out_ptr}, 1, {group_dims[1]}, {group_dims[0]}, stream); }}"
            ]
        if perm == [0, 2, 1]:
            return [
                f"  if ({size}) {{ launch_cuda_batched_transpose({names[src]}, {out_ptr}, {group_dims[0]}, {group_dims[2]}, {group_dims[1]}, stream); }}"
            ]
        g_vars = [f"tg{g}" for g in range(g_count)]
        g_params = ", ".join(f"std::size_t {v}" for v in g_vars)
        g_host_decls = [
            f"    const std::size_t aot_g{g} = {group_dims[g]};" for g in range(g_count)
        ]
        g_call_args = ", ".join(f"aot_g{g}" for g in range(g_count))
        src_group_vars = [g_vars[perm.index(s)] for s in range(g_count)]
        if perm[-1] != g_count - 1:
            # Higher-rank transpose with uncoalesced innermost source read:
            # emit a 32x32 padded shared-memory tiled kernel (dim3(32, 8)) along
            # the innermost source group (i_last) and innermost output group
            # (o_last) for full-warp coalesced reads and writes.
            o_last = g_count - 1
            src_o = perm[o_last]
            i_last = perm.index(g_count - 1)
            other_groups = [g for g in range(g_count) if g not in (i_last, o_last)]
            m_var = g_vars[i_last]
            n_var = g_vars[o_last]
            stride_lines: list[str] = []
            for s in range(g_count - 2, -1, -1):
                if s == g_count - 2:
                    stride_lines.append(
                        f"  const std::size_t ts{s} = {src_group_vars[g_count - 1]};"
                    )
                else:
                    stride_lines.append(
                        f"  const std::size_t ts{s} = ts{s + 1} * {src_group_vars[s + 1]};"
                    )
            for g in range(g_count - 2, -1, -1):
                if g == g_count - 2:
                    stride_lines.append(
                        f"  const std::size_t to{g} = {g_vars[g_count - 1]};"
                    )
                else:
                    stride_lines.append(
                        f"  const std::size_t to{g} = to{g + 1} * {g_vars[g + 1]};"
                    )
            other_prod = " * ".join(g_vars[g] for g in other_groups)
            body = [
                f"static __global__ void {kname}(const double* __restrict__ a0, double* __restrict__ out, {g_params}) {{",
                "  __shared__ double tile[32][33];",
                *stride_lines,
                "  const unsigned tx = threadIdx.x;",
                "  const unsigned ty = threadIdx.y;",
                f"  const std::size_t tiles_r = ({m_var} + 31U) >> 5U;",
                f"  const std::size_t tiles_c = ({n_var} + 31U) >> 5U;",
                "  const std::size_t tiles_rc = tiles_r * tiles_c;",
                f"  const std::size_t total_tiles = ({other_prod}) * tiles_rc;",
                "  for (std::size_t t = blockIdx.x; t < total_tiles; t += gridDim.x) {",
                "    std::size_t batch_idx, tr, tc;",
                "    if (total_tiles <= 0xffff0000U) {",
                "      const unsigned t32 = static_cast<unsigned>(t);",
                "      const unsigned trc32 = static_cast<unsigned>(tiles_rc);",
                "      const unsigned tc32 = static_cast<unsigned>(tiles_c);",
                "      const unsigned b32 = t32 / trc32;",
                "      const unsigned rem32 = t32 - b32 * trc32;",
                "      const unsigned r32 = rem32 / tc32;",
                "      batch_idx = b32; tr = r32; tc = rem32 - r32 * tc32;",
                "    } else {",
                "      batch_idx = t / tiles_rc;",
                "      const std::size_t rem_t = t - batch_idx * tiles_rc;",
                "      tr = rem_t / tiles_c;",
                "      tc = rem_t - tr * tiles_c;",
                "    }",
                "    std::size_t brem = batch_idx;",
            ]
            other_vars = [f"tb{k}" for k in range(len(other_groups))]
            for k in range(len(other_groups) - 1, -1, -1):
                g_dim = g_vars[other_groups[k]]
                if k == 0:
                    body.append(f"    const std::size_t {other_vars[k]} = brem;")
                else:
                    body.append(
                        f"    const std::size_t {other_vars[k]} = brem % {g_dim};"
                    )
                    body.append(f"    brem /= {g_dim};")
            src_base_terms = [
                f"{other_vars[k]} * ts{perm[g]}" for k, g in enumerate(other_groups)
            ]
            out_base_terms = [
                f"{other_vars[k]} * to{g}" for k, g in enumerate(other_groups)
            ]
            body += [
                f"    const std::size_t src_base = {' + '.join(src_base_terms)};",
                f"    const std::size_t out_base = {' + '.join(out_base_terms)};",
                "    const std::size_t r_in = (tr << 5U) + tx;",
                "    const std::size_t c_in0 = (tc << 5U) + ty;",
                f"    if (r_in < {m_var}) {{",
                "      #pragma unroll",
                "      for (unsigned k = 0U; k < 32U; k += 8U) {",
                "        const std::size_t c_in = c_in0 + k;",
                f"        if (c_in < {n_var}) tile[ty + k][tx] = a0[src_base + c_in * ts{src_o} + r_in];",
                "      }",
                "    }",
                "    __syncthreads();",
                "    const std::size_t c_out = (tc << 5U) + tx;",
                "    const std::size_t r_out0 = (tr << 5U) + ty;",
                f"    if (c_out < {n_var}) {{",
                "      #pragma unroll",
                "      for (unsigned k = 0U; k < 32U; k += 8U) {",
                "        const std::size_t r_out = r_out0 + k;",
                f"        if (r_out < {m_var}) out[out_base + r_out * to{i_last} + c_out] = tile[tx][ty + k];",
                "      }",
                "    }",
                "    __syncthreads();",
                "  }",
                "}",
            ]
            kernels.append("\n".join(body))
            other_host_prod = " * ".join(f"aot_g{g}" for g in other_groups)
            return [
                f"  if ({size}) {{",
                *g_host_decls,
                f"    const std::size_t aot_tr = (aot_g{i_last} + 31U) >> 5U;",
                f"    const std::size_t aot_tc = (aot_g{o_last} + 31U) >> 5U;",
                f"    const std::size_t aot_tiles = ({other_host_prod}) * aot_tr * aot_tc;",
                "    const unsigned aot_blocks = static_cast<unsigned>(aot_tiles > 65535U ? 65535U : aot_tiles);",
                f"    {kname}<<<aot_blocks, dim3(32, 8), 0, stream>>>({call_inputs}{out_ptr}, {g_call_args});",
                '    check_cuda_call(cudaGetLastError(), "AOT CUDA transpose");',
                "  }",
            ]
        # Innermost group is already contiguous in both source and output:
        # coalesced collapsed-axis 1D kernel with 32-bit division fast path
        # when n fits in uint32 (avoids emulated 64-bit integer divisions).
        body = [
            f"static __global__ void {kname}(const double* __restrict__ a0, double* __restrict__ out, std::size_t n, {g_params}) {{",
            f"  (void){g_vars[0]};",
            "  const std::size_t flat = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
            "  if (flat >= n) return;",
            "  if (n <= 0xffff0000U) {",
            "    unsigned int rem32 = static_cast<unsigned int>(flat);",
        ]
        out_coords32 = [""] * g_count
        for axis in reversed(range(g_count)):
            if axis == 0:
                body.append("    const unsigned int u0 = rem32;")
            else:
                body += [
                    f"    const unsigned int d{axis} = static_cast<unsigned int>({g_vars[axis]});",
                    f"    const unsigned int q{axis} = rem32 / d{axis};",
                    f"    const unsigned int u{axis} = rem32 - q{axis} * d{axis};",
                    f"    rem32 = q{axis};",
                ]
            out_coords32[axis] = f"u{axis}"
        src_coords32 = [""] * g_count
        src_dims32 = [""] * g_count
        for out_axis, src_axis in enumerate(perm):
            src_coords32[src_axis] = out_coords32[out_axis]
            src_dims32[src_axis] = f"static_cast<unsigned int>({g_vars[out_axis]})"
        src_idx32 = _flat_dims_coords_expr(src_coords32, src_dims32)
        body += [
            f"    out[flat] = a0[{src_idx32}];",
            "    return;",
            "  }",
            "  std::size_t rem = flat;",
        ]
        out_coords = [""] * g_count
        for axis in reversed(range(g_count)):
            if axis == 0:
                body.append("  const std::size_t c0 = rem;")
            else:
                body += [
                    f"  const std::size_t c{axis} = rem % {g_vars[axis]};",
                    f"  rem /= {g_vars[axis]};",
                ]
            out_coords[axis] = f"c{axis}"
        src_coords = [""] * g_count
        for out_axis, src_axis in enumerate(perm):
            src_coords[src_axis] = out_coords[out_axis]
        src_idx = _flat_dims_coords_expr(src_coords, src_group_vars)
        body += [f"  out[flat] = a0[{src_idx}];", "}"]
        kernels.append("\n".join(body))
        return [
            f"  if ({size}) {{",
            *g_host_decls,
            f"    {kname}<<<cuda_grid({size}), 256, 0, stream>>>({call_inputs}{out_ptr}, {size}, {g_call_args});",
            '    check_cuda_call(cudaGetLastError(), "AOT CUDA transpose");',
            "  }",
        ]
    if op == "broadcast":
        src = node.inputs[0]
        axes = tuple(node.attrs["axes"])
        rank = len(node.spec.indices)
        dims = [shape_spec.dimension_for_index(idx) for idx in node.spec.indices]
        if not axes:
            return [
                f'  if ({size}) {{ fill_from_scalar_kernel<<<cuda_grid({size}), 256, 0, stream>>>({names[src]}, {out_ptr}, {size}); check_cuda_call(cudaGetLastError(), "AOT CUDA broadcast"); }}'
            ]
        if axes == tuple(range(rank)):
            return [
                f'  if ({size}) check_cuda_call(cudaMemcpyAsync({out_ptr}, {names[src]}, ({size}) * sizeof(double), cudaMemcpyDeviceToDevice, stream), "AOT CUDA broadcast copy");'
            ]
        if axes == tuple(range(len(axes))):
            repeat_inner = _prod_expr(dims[len(axes) :], checked=True)
            return [
                f'  if ({size}) {{ broadcast_leading_kernel<<<cuda_grid({size}), 256, 0, stream>>>({names[src]}, {out_ptr}, {size}, {repeat_inner}); check_cuda_call(cudaGetLastError(), "AOT CUDA broadcast"); }}'
            ]
        if axes == tuple(range(rank - len(axes), rank)):
            inner = _spec_size(src.spec, shape_spec, checked=True)
            return [
                f'  if ({size}) {{ broadcast_trailing_kernel<<<cuda_grid({size}), 256, 0, stream>>>({names[src]}, {out_ptr}, {size}, {inner}); check_cuda_call(cudaGetLastError(), "AOT CUDA broadcast"); }}'
            ]
        body = [
            f"static __global__ void {kname}(const double* __restrict__ a0, double* __restrict__ out, std::size_t n, {dim_params}) {{",
            "  const std::size_t flat = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
            "  if (flat >= n) return;",
            "  std::size_t rem = flat;",
        ]
        coords = [""] * rank
        used_axes = set(axes)
        min_used = min(used_axes)
        for axis in range(rank - 1, min_used - 1, -1):
            dim = dims[axis]
            if axis in used_axes:
                if axis == 0:
                    body.append("  const std::size_t c0 = rem;")
                else:
                    body.append(f"  const std::size_t c{axis} = rem % ({dim});")
            if axis > min_used:
                body.append(f"  rem /= ({dim});")
            coords[axis] = f"c{axis}"
        src_idx = _flat_coords_expr([coords[a] for a in axes], src.spec, shape_spec)
        body += [f"  out[flat] = a0[{src_idx}];", "}"]
        kernels.append("\n".join(body))
        return [
            f'  if ({size}) {{ {kname}<<<cuda_grid({size}), 256, 0, stream>>>({call_inputs}{out_ptr}, {size}, {dim_args}); check_cuda_call(cudaGetLastError(), "AOT CUDA broadcast"); }}'
        ]
    if op == "reduce":
        src = node.inputs[0]
        reduced = sorted(node.attrs["axes"])
        src_rank = len(src.spec.indices)
        kept = [ax for ax in range(src_rank) if ax not in reduced]
        if not kept and reduced:
            # Multi-block grid-stride parallel scalar reduction using warp
            # shuffles and FP64 atomic accumulation across all SMs.
            src_total = _spec_size(src.spec, shape_spec, checked=True)
            return [
                f'  check_cuda_call(cudaMemsetAsync({out_ptr}, 0, sizeof(double), stream), "AOT CUDA reduce zero");',
                f'  if ({src_total}) {{ reduce_sum_all_kernel<<<cuda_reduce_grid({src_total}), 256, 0, stream>>>({names[src]}, {out_ptr}, {src_total}); check_cuda_call(cudaGetLastError(), "AOT CUDA reduce"); }}',
            ]
        if (
            kept
            and reduced
            and kept == list(range(len(kept)))
            and reduced == list(range(len(kept), src_rank))
        ):
            inner = _prod_expr(
                [
                    shape_spec.dimension_for_index(src.spec.indices[ax])
                    for ax in reduced
                ],
                checked=True,
            )
            return [
                f"  if ({size}) {{ launch_cuda_reduce_trailing({names[src]}, {out_ptr}, {size}, {inner}, stream); }}"
            ]
        if (
            kept
            and reduced
            and reduced == list(range(len(reduced)))
            and kept == list(range(len(reduced), src_rank))
        ):
            outer = _prod_expr(
                [
                    shape_spec.dimension_for_index(src.spec.indices[ax])
                    for ax in reduced
                ],
                checked=True,
            )
            return [
                f"  if ({size}) {{ launch_cuda_reduce_leading({names[src]}, {out_ptr}, {outer}, {size}, stream); }}"
            ]
        body = [
            f"static __global__ void {kname}(const double* __restrict__ a0, double* __restrict__ out, std::size_t n, {dim_params}) {{",
            "  const std::size_t flat = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
            "  if (flat >= n) return;",
        ]
        if kept:
            body.append("  std::size_t rem = flat;")
        src_coords = [""] * src_rank
        for idx_k, ax in enumerate(reversed(kept)):
            dim = shape_spec.dimension_for_index(src.spec.indices[ax])
            if idx_k == len(kept) - 1:
                body.append(f"  const std::size_t c{ax} = rem;")
            else:
                body += [
                    f"  const std::size_t c{ax} = rem % ({dim});",
                    f"  rem /= ({dim});",
                ]
            src_coords[ax] = f"c{ax}"
        body.append("  double sum = 0.0;")
        indent = "  "
        for ax in reduced:
            dim = shape_spec.dimension_for_index(src.spec.indices[ax])
            body.append(
                f"{indent}for (std::size_t c{ax} = 0; c{ax} < ({dim}); ++c{ax}) {{"
            )
            src_coords[ax] = f"c{ax}"
            indent += "  "
        src_idx = _flat_coords_expr(src_coords, src.spec, shape_spec)
        body.append(f"{indent}sum += a0[{src_idx}];")
        for _ in reduced:
            indent = indent[:-2]
            body.append(f"{indent}}}")
        body += ["  out[flat] = sum;", "}"]
        kernels.append("\n".join(body))
        return [
            f'  if ({size}) {{ {kname}<<<cuda_grid({size}), 256, 0, stream>>>({call_inputs}{out_ptr}, {size}, {dim_args}); check_cuda_call(cudaGetLastError(), "AOT CUDA reduce"); }}'
        ]
    if op == "slice":
        src = node.inputs[0]
        ranges = node.attrs["ranges"]
        rank = len(node.spec.indices)
        if shape_spec.offset_for_slice is None:
            raise ValueError("slice lowering requires shape_spec.offset_for_slice")
        offsets = [
            shape_spec.offset_for_slice(src.spec.indices[ax], start, stop)
            for ax, (start, stop) in enumerate(ranges)
        ]
        body = [
            f"static __global__ void {kname}(const double* a0, double* out, std::size_t n, {dim_params}) {{",
            "  const std::size_t flat = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
            "  if (flat >= n) return;",
            "  std::size_t rem = flat;",
        ]
        src_coords = [""] * rank
        for axis in reversed(range(rank)):
            dim = shape_spec.dimension_for_index(node.spec.indices[axis])
            body += [
                f"  const std::size_t c{axis} = rem % ({dim});",
                f"  rem /= ({dim});",
            ]
            off = offsets[axis]
            src_coords[axis] = f"c{axis}" if off == "0" else f"(({off}) + c{axis})"
        src_idx = _flat_coords_expr(src_coords, src.spec, shape_spec)
        body += [f"  out[flat] = a0[{src_idx}];", "}"]
        kernels.append("\n".join(body))
        return [
            f'  if ({size}) {{ {kname}<<<cuda_grid({size}), 256, 0, stream>>>({call_inputs}{out_ptr}, {size}, {dim_args}); check_cuda_call(cudaGetLastError(), "AOT CUDA slice"); }}'
        ]
    if op == "scatter_add":
        src = node.inputs[0]
        axis = node.attrs["axis"]
        start = _contiguous_scatter_start(node)
        if start is None:
            raise ValueError("non-contiguous scatter_add not supported in CUDA AOT")
        offset_fn = shape_spec.offset_for_slice
        if start == 0:
            offset = "0"
        else:
            if offset_fn is None:
                raise ValueError(
                    "nonzero scatter_add offset requires shape_spec.offset_for_slice"
                )
            offset = offset_fn(
                node.spec.indices[axis], start, start + len(node.attrs["positions"])
            )
        src_size = _spec_size(src.spec, shape_spec, checked=True)
        rank = len(src.spec.indices)
        body = [
            f"static __global__ void {kname}(const double* a0, double* out, std::size_t n, {dim_params}) {{",
            "  const std::size_t flat = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
            "  if (flat >= n) return;",
            "  std::size_t rem = flat;",
        ]
        dst_coords = [""] * rank
        for ax in reversed(range(rank)):
            dim = shape_spec.dimension_for_index(src.spec.indices[ax])
            body += [
                f"  const std::size_t c{ax} = rem % ({dim});",
                f"  rem /= ({dim});",
            ]
            dst_coords[ax] = (
                f"(({offset}) + c{ax})" if (ax == axis and offset != "0") else f"c{ax}"
            )
        dst_idx = _flat_coords_expr(dst_coords, node.spec, shape_spec)
        body += [f"  out[{dst_idx}] = a0[flat];", "}"]
        kernels.append("\n".join(body))
        return [
            f'  if ({size}) {{ fill_value_kernel<<<cuda_grid({size}), 256, 0, stream>>>({out_ptr}, {size}, 0.0); check_cuda_call(cudaGetLastError(), "AOT CUDA scatter zero"); }}',
            f'  if ({src_size}) {{ {kname}<<<cuda_grid({src_size}), 256, 0, stream>>>({call_inputs}{out_ptr}, {src_size}, {dim_args}); check_cuda_call(cudaGetLastError(), "AOT CUDA scatter_add"); }}',
        ]
    if op == "indexed_gather":
        src = node.inputs[0]
        axis = node.attrs["axis"]
        start = _contiguous_scatter_start(node)
        if start is None:
            raise ValueError("non-contiguous indexed_gather not supported in CUDA AOT")
        offset_fn = shape_spec.offset_for_slice
        if start == 0:
            offset = "0"
        else:
            if offset_fn is None:
                raise ValueError(
                    "nonzero indexed_gather offset requires shape_spec.offset_for_slice"
                )
            offset = offset_fn(
                src.spec.indices[axis], start, start + len(node.attrs["positions"])
            )
        rank = len(node.spec.indices)
        body = [
            f"static __global__ void {kname}(const double* a0, double* out, std::size_t n, {dim_params}) {{",
            "  const std::size_t flat = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
            "  if (flat >= n) return;",
            "  std::size_t rem = flat;",
        ]
        src_coords = [""] * rank
        for ax in reversed(range(rank)):
            dim = shape_spec.dimension_for_index(node.spec.indices[ax])
            body += [
                f"  const std::size_t c{ax} = rem % ({dim});",
                f"  rem /= ({dim});",
            ]
            src_coords[ax] = (
                f"(({offset}) + c{ax})" if (ax == axis and offset != "0") else f"c{ax}"
            )
        src_idx = _flat_coords_expr(src_coords, src.spec, shape_spec)
        body += [f"  out[flat] = a0[{src_idx}];", "}"]
        kernels.append("\n".join(body))
        return [
            f'  if ({size}) {{ {kname}<<<cuda_grid({size}), 256, 0, stream>>>({call_inputs}{out_ptr}, {size}, {dim_args}); check_cuda_call(cudaGetLastError(), "AOT CUDA indexed_gather"); }}'
        ]
    if op == "concat":
        axis = node.attrs["axis"]
        rank = len(node.spec.indices)
        launches = []
        for idx_src, src in enumerate(node.inputs):
            sub_kname = f"{kname}_s{idx_src}"
            src_size = _spec_size(src.spec, shape_spec, checked=True)
            body = [
                f"static __global__ void {sub_kname}(const double* a0, double* out, std::size_t n, std::size_t axis_offset, {dim_params}) {{",
                "  const std::size_t flat = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
                "  if (flat >= n) return;",
                "  std::size_t rem = flat;",
            ]
            dst_coords = [""] * rank
            for ax in reversed(range(rank)):
                dim = shape_spec.dimension_for_index(src.spec.indices[ax])
                body += [
                    f"  const std::size_t c{ax} = rem % ({dim});",
                    f"  rem /= ({dim});",
                ]
                dst_coords[ax] = f"(axis_offset + c{ax})" if ax == axis else f"c{ax}"
            dst_idx = _flat_coords_expr(dst_coords, node.spec, shape_spec)
            body += [f"  out[{dst_idx}] = a0[flat];", "}"]
            kernels.append("\n".join(body))
            launches.append(
                (
                    sub_kname,
                    names[src],
                    src_size,
                    shape_spec.dimension_for_index(src.spec.indices[axis]),
                )
            )
        out_lines = ["  {", "    std::size_t axis_offset = 0;"]
        for sub_kname, src_name, src_size, src_axis_dim in launches:
            out_lines.append(
                f'    if ({src_size}) {{ {sub_kname}<<<cuda_grid({src_size}), 256, 0, stream>>>({src_name}, {out_ptr}, {src_size}, axis_offset, {dim_args}); check_cuda_call(cudaGetLastError(), "AOT CUDA concat"); }}'
            )
            out_lines.append(
                f"    axis_offset = checked_add(axis_offset, {src_axis_dim});"
            )
        out_lines.append("  }")
        return out_lines
    if op == "einsum":
        labels = node.attrs["labels"]
        output = tuple(node.attrs["output"])
        dims = _label_dims(node, shape_spec)
        reduced = [lbl for lbl in sorted(dims) if lbl not in output]
        if not output and reduced:
            # Multi-block grid-stride parallel scalar einsum across all SMs
            # using warp shuffles and FP64 atomic accumulation.
            red_dims = [dims[lbl] for lbl in reduced]
            red_total = (
                red_dims[0]
                if len(red_dims) == 1
                else "checked_product({" + ", ".join(red_dims) + "})"
            )
            alpha_hex = _fraction_hex(node.attrs["coefficient"])
            all_flat_match = all(
                tuple(src_labels) == tuple(reduced) for src_labels in labels
            )
            if all_flat_match:
                factors = [f"a{i}[aot_idx]" for i in range(len(node.inputs))]
                body = [
                    f"static __global__ void {kname}({sig_inputs}double* out, std::size_t aot_total) {{",
                    "  double aot_sum = 0.0;",
                    "  const std::size_t aot_tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
                    "  const std::size_t aot_stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;",
                    "  for (std::size_t aot_idx = aot_tid; aot_idx < aot_total; aot_idx += aot_stride) {",
                    f"    aot_sum += {' * '.join(factors)};",
                    "  }",
                    "  const double block_sum = block_reduce_sum_256(aot_sum);",
                    f"  if (threadIdx.x == 0U) atomicAdd(out, {alpha_hex} * block_sum);",
                    "}",
                ]
                kernels.append("\n".join(body))
                return [
                    f'  check_cuda_call(cudaMemsetAsync({out_ptr}, 0, sizeof(double), stream), "AOT CUDA einsum zero");',
                    f'  if ({red_total}) {{ {kname}<<<cuda_reduce_grid({red_total}), 256, 0, stream>>>({call_inputs}{out_ptr}, {red_total}); check_cuda_call(cudaGetLastError(), "AOT CUDA einsum"); }}',
                ]

            body = [
                f"static __global__ void {kname}({sig_inputs}double* out, std::size_t aot_total, {dim_params}) {{",
                "  double aot_sum = 0.0;",
                "  const std::size_t aot_tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
                "  const std::size_t aot_stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;",
                "  for (std::size_t aot_idx = aot_tid; aot_idx < aot_total; aot_idx += aot_stride) {",
            ]
            if len(reduced) == 1:
                body.append(f"    const std::size_t l{reduced[0]} = aot_idx;")
            else:
                body.append("    std::size_t aot_rem = aot_idx;")
                for pos in range(len(reduced) - 1, -1, -1):
                    lbl = reduced[pos]
                    dim = dims[lbl]
                    if pos == 0:
                        body.append(f"    const std::size_t l{lbl} = aot_rem;")
                    else:
                        body.append(
                            f"    const std::size_t l{lbl} = aot_rem % ({dim});"
                        )
                        body.append(f"    aot_rem /= ({dim});")
            factors = []
            for idx_src, (src, src_labels) in enumerate(
                zip(node.inputs, labels, strict=True)
            ):
                idx = _flat_coords_expr(
                    [f"l{lbl}" for lbl in src_labels], src.spec, shape_spec
                )
                factors.append(f"a{idx_src}[{idx}]")
            body += [
                f"    aot_sum += {' * '.join(factors)};",
                "  }",
                "  const double block_sum = block_reduce_sum_256(aot_sum);",
                f"  if (threadIdx.x == 0U) atomicAdd(out, {alpha_hex} * block_sum);",
                "}",
            ]
            kernels.append("\n".join(body))
            return [
                f'  check_cuda_call(cudaMemsetAsync({out_ptr}, 0, sizeof(double), stream), "AOT CUDA einsum zero");',
                f'  if ({red_total}) {{ {kname}<<<cuda_reduce_grid({red_total}), 256, 0, stream>>>({call_inputs}{out_ptr}, {red_total}, {dim_args}); check_cuda_call(cudaGetLastError(), "AOT CUDA einsum"); }}',
            ]
        body = [
            f"static __global__ void {kname}({sig_inputs}double* out, std::size_t n, {dim_params}) {{",
            "  const std::size_t flat = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
            "  if (flat >= n) return;",
        ]
        if output:
            body.append("  std::size_t rem = flat;")
        for lbl in reversed(output):
            dim = dims[lbl]
            body += [
                f"  const std::size_t l{lbl} = rem % ({dim});",
                f"  rem /= ({dim});",
            ]
        body.append("  double sum = 0.0;")
        indent = "  "
        for lbl in reduced:
            dim = dims[lbl]
            body.append(
                f"{indent}for (std::size_t l{lbl} = 0; l{lbl} < ({dim}); ++l{lbl}) {{"
            )
            indent += "  "
        factors = []
        for idx_src, (src, src_labels) in enumerate(
            zip(node.inputs, labels, strict=True)
        ):
            idx = _flat_coords_expr(
                [f"l{lbl}" for lbl in src_labels], src.spec, shape_spec
            )
            factors.append(f"a{idx_src}[{idx}]")
        body.append(f"{indent}sum += {' * '.join(factors)};")
        for _ in reduced:
            indent = indent[:-2]
            body.append(f"{indent}}}")
        body += [
            f"  out[flat] = {_fraction_hex(node.attrs['coefficient'])} * sum;",
            "}",
        ]
        kernels.append("\n".join(body))
        return [
            f'  if ({size}) {{ {kname}<<<cuda_grid({size}), 256, 0, stream>>>({call_inputs}{out_ptr}, {size}, {dim_args}); check_cuda_call(cudaGetLastError(), "AOT CUDA einsum"); }}'
        ]
    if op == "runtime_segment_sum":
        src, _off = node.inputs
        axis = node.attrs["axis"]
        src_dims = [shape_spec.dimension_for_index(idx) for idx in src.spec.indices]
        dst_dims = [shape_spec.dimension_for_index(idx) for idx in node.spec.indices]
        outer_expr = _product_expr(src_dims[:axis])
        inner_expr = _product_expr(src_dims[axis + 1 :])
        src_axis_dim = src_dims[axis]
        num_seg = dst_dims[axis]
        if axis == len(src.spec.indices) - 1:
            # Statically inner == 1: assign one 32-thread warp per (o, g) segment
            # for coalesced reads and warp-shuffle reduction across variable-length segments.
            body = [
                f"static __global__ void {kname}({sig_inputs}double* out, std::size_t aot_og, std::size_t aot_src_dim, std::size_t aot_num_seg) {{",
                "  const std::size_t warp_id = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5U;",
                "  if (warp_id >= aot_og) return;",
                "  const unsigned lane = threadIdx.x & 31U;",
                "  const std::size_t g = warp_id % aot_num_seg;",
                "  const std::size_t o = warp_id / aot_num_seg;",
                "  const std::int64_t s0 = a1[g];",
                "  const std::int64_t s1 = a1[g + 1];",
                "  if (s0 < 0 || s1 < s0 || static_cast<std::size_t>(s1) > aot_src_dim) {",
                "    if (lane == 0U) out[warp_id] = NAN;",
                "    return;",
                "  }",
                "  double sum = 0.0;",
                "  const double* const base = a0 + o * aot_src_dim;",
                "  for (std::size_t e = static_cast<std::size_t>(s0) + lane; e < static_cast<std::size_t>(s1); e += 32U) {",
                "    sum += base[e];",
                "  }",
                "  for (int offset = 16; offset > 0; offset >>= 1) {",
                "    sum += __shfl_down_sync(0xffffffffU, sum, offset);",
                "  }",
                "  if (lane == 0U) out[warp_id] = sum;",
                "}",
            ]
            kernels.append("\n".join(body))
            return [
                f"  if ({size}) {{",
                f"    const std::size_t aot_og = {size};",
                f"    {kname}<<<static_cast<unsigned>((aot_og + 7U) / 8U), 256, 0, stream>>>({call_inputs}{out_ptr}, aot_og, {src_axis_dim}, {num_seg});",
                '    check_cuda_call(cudaGetLastError(), "AOT CUDA runtime_segment_sum");',
                "  }",
            ]
        # General inner > 1: dispatch 2D block-per-segment when inner >= 64 to
        # eliminate warp divergence across uneven segments and % inner / inner divides.
        kname_blk = f"{kname}_blk"
        body_1d = [
            f"static __global__ void {kname}({sig_inputs}double* out, std::size_t n, std::size_t inner, std::size_t src_dim, std::size_t num_seg) {{",
            "  const std::size_t flat = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
            "  if (flat >= n) return;",
            "  const std::size_t j = flat % inner;",
            "  const std::size_t og = flat / inner;",
            "  const std::size_t g = og % num_seg;",
            "  const std::size_t o = og / num_seg;",
            "  const std::int64_t s0 = a1[g];",
            "  const std::int64_t s1 = a1[g + 1];",
            "  if (s0 < 0 || s1 < s0 || static_cast<std::size_t>(s1) > src_dim) { out[flat] = NAN; return; }",
            "  double sum = 0.0;",
            "  for (std::size_t e = static_cast<std::size_t>(s0); e < static_cast<std::size_t>(s1); ++e) {",
            "    sum += a0[(o * src_dim + e) * inner + j];",
            "  }",
            "  out[flat] = sum;",
            "}",
        ]
        body_2d = [
            f"static __global__ void {kname_blk}({sig_inputs}double* out, std::size_t inner, std::size_t src_dim, std::size_t num_seg) {{",
            "  const std::size_t og = static_cast<std::size_t>(blockIdx.x);",
            "  const std::size_t j = static_cast<std::size_t>(blockIdx.y) * blockDim.x + threadIdx.x;",
            "  if (j >= inner) return;",
            "  const std::size_t g = og % num_seg;",
            "  const std::size_t o = og / num_seg;",
            "  const std::int64_t s0 = a1[g];",
            "  const std::int64_t s1 = a1[g + 1];",
            "  if (s0 < 0 || s1 < s0 || static_cast<std::size_t>(s1) > src_dim) { out[og * inner + j] = NAN; return; }",
            "  double sum = 0.0;",
            "  for (std::size_t e = static_cast<std::size_t>(s0); e < static_cast<std::size_t>(s1); ++e) {",
            "    sum += a0[(o * src_dim + e) * inner + j];",
            "  }",
            "  out[og * inner + j] = sum;",
            "}",
        ]
        kernels.append("\n".join(body_1d))
        kernels.append("\n".join(body_2d))
        og_expr = _product_expr([outer_expr, num_seg])
        return [
            f"  if ({size}) {{",
            f"    const std::size_t aot_inner = {inner_expr};",
            f"    const std::size_t aot_og = {og_expr};",
            "    if (aot_inner >= 64U && cuda_grid(aot_inner) <= 65535U) {",
            "      const dim3 aot_grid(static_cast<unsigned>(aot_og), cuda_grid(aot_inner), 1U);",
            f"      {kname_blk}<<<aot_grid, 256, 0, stream>>>({call_inputs}{out_ptr}, aot_inner, {src_axis_dim}, {num_seg});",
            "    } else {",
            f"      {kname}<<<cuda_grid({size}), 256, 0, stream>>>({call_inputs}{out_ptr}, {size}, aot_inner, {src_axis_dim}, {num_seg});",
            "    }",
            '    check_cuda_call(cudaGetLastError(), "AOT CUDA runtime_segment_sum");',
            "  }",
        ]
    if op == "runtime_segment_broadcast":
        src, _off = node.inputs
        axis = node.attrs["axis"]
        src_dims = [shape_spec.dimension_for_index(idx) for idx in src.spec.indices]
        dst_dims = [shape_spec.dimension_for_index(idx) for idx in node.spec.indices]
        src_size = _spec_size(src.spec, shape_spec, checked=True)
        outer_expr = _product_expr(dst_dims[:axis])
        inner_expr = _product_expr(dst_dims[axis + 1 :])
        dst_axis_dim = dst_dims[axis]
        num_seg = src_dims[axis]
        kname_blk = f"{kname}_blk"
        body_1d = [
            f"static __global__ void {kname}({sig_inputs}double* out, std::size_t src_n, std::size_t out_n, std::size_t inner, std::size_t dst_dim, std::size_t num_seg) {{",
            "  const std::size_t flat = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
            "  if (flat >= src_n) return;",
            "  const std::size_t j = flat % inner;",
            "  const std::size_t og = flat / inner;",
            "  const std::size_t g = og % num_seg;",
            "  const std::size_t o = og / num_seg;",
            "  const std::int64_t s0 = a1[g];",
            "  const std::int64_t s1 = a1[g + 1];",
            "  if (s0 < 0 || s1 < s0 || static_cast<std::size_t>(s1) > dst_dim) { if (out_n > 0) out[0] = NAN; return; }",
            "  const double val = a0[flat];",
            "  for (std::size_t e = static_cast<std::size_t>(s0); e < static_cast<std::size_t>(s1); ++e) {",
            "    out[(o * dst_dim + e) * inner + j] = val;",
            "  }",
            "}",
        ]
        body_2d = [
            f"static __global__ void {kname_blk}({sig_inputs}double* out, std::size_t out_n, std::size_t inner, std::size_t dst_dim, std::size_t num_seg) {{",
            "  const std::size_t og = static_cast<std::size_t>(blockIdx.x);",
            "  const std::size_t j = static_cast<std::size_t>(blockIdx.y) * blockDim.x + threadIdx.x;",
            "  if (j >= inner) return;",
            "  const std::size_t g = og % num_seg;",
            "  const std::size_t o = og / num_seg;",
            "  const std::int64_t s0 = a1[g];",
            "  const std::int64_t s1 = a1[g + 1];",
            "  if (s0 < 0 || s1 < s0 || static_cast<std::size_t>(s1) > dst_dim) { if (out_n > 0) out[0] = NAN; return; }",
            "  const double val = a0[og * inner + j];",
            "  for (std::size_t e = static_cast<std::size_t>(s0); e < static_cast<std::size_t>(s1); ++e) {",
            "    out[(o * dst_dim + e) * inner + j] = val;",
            "  }",
            "}",
        ]
        kernels.append("\n".join(body_1d))
        kernels.append("\n".join(body_2d))
        og_expr = _product_expr([outer_expr, num_seg])
        return [
            f'  if ({size}) {{ check_cuda_call(cudaMemsetAsync({out_ptr}, 0, ({size}) * sizeof(double), stream), "AOT CUDA runtime_segment_broadcast zero"); }}',
            f"  if ({src_size}) {{",
            f"    const std::size_t aot_inner = {inner_expr};",
            f"    const std::size_t aot_og = {og_expr};",
            "    if (aot_inner >= 64U && cuda_grid(aot_inner) <= 65535U) {",
            "      const dim3 aot_grid(static_cast<unsigned>(aot_og), cuda_grid(aot_inner), 1U);",
            f"      {kname_blk}<<<aot_grid, 256, 0, stream>>>({call_inputs}{out_ptr}, {size}, aot_inner, {dst_axis_dim}, {num_seg});",
            "    } else {",
            f"      {kname}<<<cuda_grid({src_size}), 256, 0, stream>>>({call_inputs}{out_ptr}, {src_size}, {size}, aot_inner, {dst_axis_dim}, {num_seg});",
            "    }",
            '    check_cuda_call(cudaGetLastError(), "AOT CUDA runtime_segment_broadcast");',
            "  }",
        ]
    if op == "grouped_einsum":
        lhs, rhs, _off = node.inputs
        labels = node.attrs["labels"]
        output = tuple(node.attrs["output"])
        dims = _grouped_label_dims(node, shape_spec)
        reduced = [lbl for lbl in sorted(dims) if lbl not in output]
        num_groups = shape_spec.dimension_for_index(node.spec.indices[0])
        elem_dim = shape_spec.dimension_for_index(lhs.spec.indices[0])
        grecipe = _grouped_gemm_recipe(node, shape_spec)
        if grecipe is not None:
            # 16x16 bank-conflict-free shared-memory tiled cooperative GEMM across
            # ragged segments [s0, s1) with coalesced global loads for all 4 transposes.
            a_load_lines = (
                [
                    "      const std::size_t ak = kt + ty;",
                    "      const std::size_t am = tile_row + tx;",
                    "      As[tx][ty] = (ak < aot_k && am < aot_m) ? a_e[ak * aot_m + am] : 0.0;",
                ]
                if grecipe.a_trans
                else [
                    "      const std::size_t ak = kt + tx;",
                    "      As[ty][tx] = (row < aot_m && ak < aot_k) ? a_e[row * aot_k + ak] : 0.0;",
                ]
            )
            b_load_lines = (
                [
                    "      const std::size_t bn = tile_col + ty;",
                    "      const std::size_t bk = kt + tx;",
                    "      Bs[tx][ty] = (bn < aot_n && bk < aot_k) ? b_e[bn * aot_k + bk] : 0.0;",
                ]
                if grecipe.b_trans
                else [
                    "      const std::size_t bk = kt + ty;",
                    "      Bs[ty][tx] = (bk < aot_k && col < aot_n) ? b_e[bk * aot_n + col] : 0.0;",
                ]
            )
            body = [
                f"static __global__ void {kname}(const double* a0, const double* a1, const std::int64_t* a2, double* out,",
                "                               std::size_t aot_elems, std::size_t aot_m, std::size_t aot_k, std::size_t aot_n) {",
                "  __shared__ double As[16][17];",
                "  __shared__ double Bs[16][17];",
                "  const std::size_t g = static_cast<std::size_t>(blockIdx.x);",
                "  const unsigned tx = threadIdx.x;",
                "  const unsigned ty = threadIdx.y;",
                "  const std::size_t tile_row = static_cast<std::size_t>(blockIdx.y) * 16U;",
                "  const std::size_t tile_col = static_cast<std::size_t>(blockIdx.z) * 16U;",
                "  const std::size_t row = tile_row + ty;",
                "  const std::size_t col = tile_col + tx;",
                "  const std::int64_t s0 = a2[g];",
                "  const std::int64_t s1 = a2[g + 1];",
                "  if (s0 < 0 || s1 < s0 || static_cast<std::size_t>(s1) > aot_elems) {",
                "    if (row < aot_m && col < aot_n) out[(g * aot_m + row) * aot_n + col] = NAN;",
                "    return;",
                "  }",
                "  double acc = 0.0;",
                "  const std::size_t a_stride = aot_m * aot_k;",
                "  const std::size_t b_stride = aot_k * aot_n;",
                "  for (std::size_t e = static_cast<std::size_t>(s0); e < static_cast<std::size_t>(s1); ++e) {",
                "    const double* const a_e = a0 + e * a_stride;",
                "    const double* const b_e = a1 + e * b_stride;",
                "    for (std::size_t kt = 0; kt < aot_k; kt += 16U) {",
                *a_load_lines,
                *b_load_lines,
                "      __syncthreads();",
                "      #pragma unroll",
                "      for (unsigned p = 0; p < 16U; ++p) acc += As[ty][p] * Bs[p][tx];",
                "      __syncthreads();",
                "    }",
                "  }",
                f"  if (row < aot_m && col < aot_n) out[(g * aot_m + row) * aot_n + col] = {grecipe.alpha_hex} * acc;",
                "}",
            ]
            kernels.append("\n".join(body))
            return [
                f"  if ({size}) {{",
                f"    const std::size_t aot_groups = {num_groups};",
                f"    const std::size_t aot_m = {grecipe.m_expr};",
                f"    const std::size_t aot_k = {grecipe.k_expr};",
                f"    const std::size_t aot_n = {grecipe.n_expr};",
                "    const dim3 aot_grid(static_cast<unsigned>(aot_groups), static_cast<unsigned>((aot_m + 15U) / 16U), static_cast<unsigned>((aot_n + 15U) / 16U));",
                "    const dim3 aot_block(16U, 16U, 1U);",
                f"    {kname}<<<aot_grid, aot_block, 0, stream>>>({call_inputs}{out_ptr}, {elem_dim}, aot_m, aot_k, aot_n);",
                '    check_cuda_call(cudaGetLastError(), "AOT CUDA grouped_einsum tiled");',
                "  }",
            ]
        body = [
            f"static __global__ void {kname}({sig_inputs}double* out, std::size_t n, {dim_params}) {{",
            "  const std::size_t flat = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
            "  if (flat >= n) return;",
            "  std::size_t rem = flat;",
        ]
        for lbl in reversed(output):
            dim = dims[lbl]
            body += [
                f"  const std::size_t l{lbl} = rem % ({dim});",
                f"  rem /= ({dim});",
            ]
        body += [
            "  const std::size_t g = rem;",
            "  const std::int64_t s0 = a2[g];",
            "  const std::int64_t s1 = a2[g + 1];",
            f"  if (s0 < 0 || s1 < s0 || static_cast<std::size_t>(s1) > ({elem_dim})) {{ out[flat] = NAN; return; }}",
            "  double sum = 0.0;",
            "  for (std::size_t e = static_cast<std::size_t>(s0); e < static_cast<std::size_t>(s1); ++e) {",
        ]
        indent = "    "
        for lbl in reduced:
            dim = dims[lbl]
            body.append(
                f"{indent}for (std::size_t l{lbl} = 0; l{lbl} < ({dim}); ++l{lbl}) {{"
            )
            indent += "  "
        lhs_idx = _flat_coords_expr(
            ["e", *(f"l{lbl}" for lbl in labels[0])], lhs.spec, shape_spec
        )
        rhs_idx = _flat_coords_expr(
            ["e", *(f"l{lbl}" for lbl in labels[1])], rhs.spec, shape_spec
        )
        body.append(f"{indent}sum += a0[{lhs_idx}] * a1[{rhs_idx}];")
        for _ in reduced:
            indent = indent[:-2]
            body.append(f"{indent}}}")
        body += [
            "  }",
            f"  out[flat] = {_fraction_hex(node.attrs['coefficient'])} * sum;",
            "}",
        ]
        kernels.append("\n".join(body))
        return [
            f'  if ({size}) {{ {kname}<<<cuda_grid({size}), 256, 0, stream>>>({call_inputs}{out_ptr}, {size}, {dim_args}); check_cuda_call(cudaGetLastError(), "AOT CUDA grouped_einsum"); }}'
        ]
    raise ValueError(f"unsupported TensorIR op for runtime-shape AOT CUDA: {op!r}")


def _emit_cuda_program_body(
    program: Program,
    plan: _PreparedProgramPlan,
    kernel_prefix: str,
    out_struct: str,
    all_outputs: tuple[str, ...],
    shape_spec: RuntimeShapeSpec,
    kernels: list[str],
    *,
    indent: str = "",
) -> list[str]:
    nodes, fusion, arena = plan.nodes, plan.fusion, plan.arena
    absorbed = frozenset() if fusion is None else fusion.absorbed
    groups = {} if fusion is None else fusion.groups
    view_aliases = plan.view_aliases
    gemm_overrides = plan.gemm_overrides
    residual_adds = plan.residual_adds
    body_lines: list[str] = []
    inputs = _ordered_inputs(program)
    input_nodes = {n.attrs["name"]: n for n in program.live_nodes if n.op == "input"}
    for name in inputs:
        sz = _spec_size(input_nodes[name].spec, shape_spec, checked=True)
        body_lines.append(
            f'{indent}  if ({sz} && !inputs.{name}) throw std::invalid_argument("null AOT CUDA input {name}");'
        )
    if arena.slots:
        body_lines.append(f"{indent}  std::size_t arena_cursor = 0;")
    for slot, size_expr in enumerate(arena.sizes):
        body_lines += [
            f"{indent}  double* const s{slot} = arena + arena_cursor;",
            f"{indent}  arena_cursor = checked_add(arena_cursor, {size_expr});",
        ]
    names: dict[Node, str] = {}
    for idx, node in enumerate(nodes):
        if node.op == "input":
            names[node] = f"inputs.{node.attrs['name']}"
        elif node in absorbed:
            continue
        elif node in view_aliases:
            if node.op == "reshape":
                src = node.inputs[0]
                src_size = _spec_size(src.spec, shape_spec, checked=True)
                size = _spec_size(node.spec, shape_spec, checked=True)
                body_lines.append(
                    f'{indent}  if ({src_size} != {size}) throw std::invalid_argument("AOT CUDA reshape mismatch");'
                )
            names[node] = names[view_aliases[node]]
        else:
            slot = arena.node_slots[idx]
            out_ptr = f"s{slot}"
            names[node] = out_ptr
            stmts = (
                _emit_cuda_fused_group(
                    groups[node],
                    idx,
                    kernel_prefix,
                    out_ptr,
                    names,
                    shape_spec,
                    kernels,
                    residual_add=residual_adds.get(node),
                )
                if node in groups
                else _emit_cuda_node(
                    node,
                    idx,
                    kernel_prefix,
                    out_ptr,
                    names,
                    shape_spec,
                    kernels,
                    gemm_override=gemm_overrides.get(node),
                    residual_add=residual_adds.get(node),
                )
            )
            for stmt in stmts:
                body_lines.append(indent + stmt)
    body_lines.append(f"{indent}  if (device_nonfinite_flag) {{")
    for out_name, out_node in program.outputs.items():
        del out_name
        out_sz = _spec_size(out_node.spec, shape_spec, checked=True)
        body_lines.append(
            f'{indent}    if ({out_sz}) {{ audit_finite_kernel<<<cuda_grid({out_sz}), 256, 0, stream>>>({names[out_node]}, {out_sz}, device_nonfinite_flag); check_cuda_call(cudaGetLastError(), "AOT CUDA audit"); }}'
        )
    body_lines.append(f"{indent}  }}")
    ret_fields = ", ".join(
        names[program.outputs[name]] if name in program.outputs else "nullptr"
        for name in all_outputs
    )
    body_lines.append(f"{indent}  return {out_struct}{{{ret_fields}}};")
    return body_lines


def _emit_cublas_scope_decls() -> list[str]:
    """Emit shared process-wide cuBLAS mutex and once-per-call validation guard."""
    return [
        "#ifndef GENERATIVEQC_TENSOR_AOT_CUBLAS_MUTEX_DEFINED",
        "#define GENERATIVEQC_TENSOR_AOT_CUBLAS_MUTEX_DEFINED",
        "namespace generativeqc::tensor::detail {",
        "inline std::mutex& cublas_handle_mutex() {",
        "  static std::mutex mutex;",
        "  return mutex;",
        "}",
        "}  // namespace generativeqc::tensor::detail",
        "#endif",
        "#ifndef GENERATIVEQC_TENSOR_AOT_CUBLAS_SCOPE_DEFINED",
        "#define GENERATIVEQC_TENSOR_AOT_CUBLAS_SCOPE_DEFINED",
        "namespace generativeqc::tensor::detail {",
        "struct CublasExecutionScope {",
        "  std::unique_lock<std::mutex> lock;",
        "  bool validated = false;",
        "  CublasExecutionScope() : lock(cublas_handle_mutex(), std::defer_lock) {}",
        "  void acquire(cublasHandle_t handle, cudaStream_t stream) {",
        "    if (validated) return;",
        "    // Hold the handle mutex from the first non-trivial GEMM through function",
        "    // exit so concurrent threads sharing one handle cannot mutate its stream",
        "    // or pointer mode mid-call; AOT bodies never synchronize or invoke callbacks.",
        "    if (!lock.owns_lock()) lock.lock();",
        "    cublasPointerMode_t pointer_mode = CUBLAS_POINTER_MODE_HOST;",
        "    if (cublasGetPointerMode(handle, &pointer_mode) != CUBLAS_STATUS_SUCCESS) {",
        '      throw std::runtime_error("cuBLAS get pointer mode");',
        "    }",
        "    if (pointer_mode != CUBLAS_POINTER_MODE_HOST) {",
        '      throw std::invalid_argument("cuBLAS handle must use CUBLAS_POINTER_MODE_HOST");',
        "    }",
        "    cudaStream_t bound_stream = nullptr;",
        "    if (cublasGetStream(handle, &bound_stream) != CUBLAS_STATUS_SUCCESS) {",
        '      throw std::runtime_error("cuBLAS get stream");',
        "    }",
        "    if (bound_stream != stream) {",
        '      throw std::invalid_argument("cuBLAS handle must already be bound to the requested CUDA stream");',
        "    }",
        "    validated = true;",
        "  }",
        "};",
        "}  // namespace generativeqc::tensor::detail",
        "#endif",
    ]


def emit_runtime_aot_cuda(
    functions: Iterable[RuntimeAotFunction],
    shape_spec: RuntimeShapeSpec,
    *,
    namespace: str,
    banner: str = "Generated by generativeqc_compiler.tensor.runtime_aot; do not edit.",
    fuse_elementwise: bool = True,
    cross_size_reuse: bool = True,
) -> str:
    """Emit a self-contained dynamic-dimension FP64 CUDA/cuBLAS header."""
    fn_list = tuple(functions)
    if not fn_list:
        raise ValueError("at least one RuntimeAotFunction is required")
    _validate_aot_bundle(fn_list, shape_spec)
    has_scaled = any(
        node.op == "scaled_bilinear"
        for fn in fn_list
        for prog in fn.all_programs()
        for node in _execution_nodes(prog)
    )
    kernels: list[str] = []
    body_lines: list[str] = []
    emitted_structs: set[str] = set()
    for fn in fn_list:
        in_struct = fn.inputs_struct or f"{fn.name}_Inputs"
        out_struct = fn.outputs_struct or f"{fn.name}_Outputs"
        outputs = tuple(fn.program.outputs)
        if in_struct not in emitted_structs:
            emitted_structs.add(in_struct)
            body_lines += [
                f"struct {in_struct} {{",
                *_input_field_decls(fn.program),
                "};",
            ]
        if out_struct not in emitted_structs:
            emitted_structs.add(out_struct)
            body_lines += [
                f"struct {out_struct} {{",
                *(f"  const double* {name}{{}};" for name in outputs),
                "};",
            ]
        main_plan = _plan_runtime_program(
            fn.program,
            shape_spec,
            fuse_elementwise=fuse_elementwise,
            cross_size_reuse=cross_size_reuse,
        )
        arena = main_plan.arena
        spec_plans: dict[str, _PreparedProgramPlan] = {}
        spec_arenas: dict[str, SymbolicArenaPlan] = {}
        for spec in fn.specializations:
            s_plan = _plan_runtime_program(
                spec.program,
                shape_spec,
                fuse_elementwise=fuse_elementwise,
                cross_size_reuse=cross_size_reuse,
            )
            spec_plans[spec.suffix] = s_plan
            spec_arenas[spec.suffix] = s_plan.arena
        body_lines.append(
            f'inline constexpr char k_{fn.name}_equation_hash[] = "{fn.program.logical_hash}";'
        )
        body_lines.append(
            f'inline constexpr char k_{fn.name}_arena_identity[] = "{arena.identity}";'
        )
        for spec in fn.specializations:
            s_arena = spec_arenas[spec.suffix]
            body_lines.append(
                f'inline constexpr char k_{fn.name}_{spec.suffix}_equation_hash[] = "{spec.program.logical_hash}";'
            )
            body_lines.append(
                f'inline constexpr char k_{fn.name}_{spec.suffix}_arena_identity[] = "{s_arena.identity}";'
            )
        body_lines += _emit_work_query(fn, shape_spec)
        body_lines += _emit_arena_query(fn, arena, spec_arenas, shape_spec)
        body_lines += [
            f"inline {out_struct} run_{fn.name}_cuda({shape_spec.dim_params()},",
            f"    const {in_struct}& inputs, double* arena, std::size_t arena_elements,",
            "    cublasHandle_t handle, cudaStream_t stream = nullptr, int* device_nonfinite_flag = nullptr) {",
            *shape_spec.runtime_check_stmts(),
            *fn.runtime_check_stmts(),
            *shape_spec.derived_decls(),
            f"  const std::size_t required = {fn.name}_arena_elements({', '.join(shape_spec.dimensions)});",
            '  if (required && !arena) throw std::invalid_argument("null AOT CUDA arena");',
            '  if (arena_elements < required) throw std::length_error("AOT CUDA arena too small");',
            '  if (!handle) throw std::invalid_argument("null cuBLAS handle");',
            "  generativeqc::tensor::detail::CublasExecutionScope cublas_scope;",
            "  (void)cublas_scope;",
        ]
        for spec in fn.specializations:
            s_plan = spec_plans[spec.suffix]
            body_lines.append(f"  if ({spec.condition}) {{")
            body_lines += _emit_cuda_program_body(
                spec.program,
                s_plan,
                f"{fn.name}_{spec.suffix}",
                out_struct,
                outputs,
                shape_spec,
                kernels,
                indent="  ",
            )
            body_lines.append("  }")
        body_lines += _emit_cuda_program_body(
            fn.program,
            main_plan,
            fn.name,
            out_struct,
            outputs,
            shape_spec,
            kernels,
        )
        body_lines.append("}")
    lines = [
        f"// {banner}",
        "#pragma once",
        "#include <algorithm>",
        "#include <cmath>",
        "#include <cstddef>",
        "#include <cstdint>",
        "#include <cublas_v2.h>",
        "#include <cuda_runtime.h>",
        "#include <initializer_list>",
        "#include <limits>",
        "#include <mutex>",
        "#include <stdexcept>",
        *_emit_cublas_scope_decls(),
        *_common_preamble(namespace, include_scaled_bilinear=False),
        *_emit_cuda_helpers(include_scaled_bilinear=has_scaled),
        *kernels,
        *body_lines,
        f"}}  // namespace {namespace}",
    ]
    return "\n".join(lines) + "\n"


def _emit_cuda_stage_slice(
    plan: _PreparedProgramPlan,
    kernel_prefix: str,
    shape_spec: RuntimeShapeSpec,
    kernels: list[str],
    start_idx: int,
    stop_idx: int,
    *,
    indent: str = "",
) -> tuple[list[str], dict[Node, str]]:
    """Emit arena slot pointers and CUDA node execution for ``nodes[start_idx:stop_idx]``."""
    nodes, fusion, arena = plan.nodes, plan.fusion, plan.arena
    absorbed = frozenset() if fusion is None else fusion.absorbed
    groups = {} if fusion is None else fusion.groups
    view_aliases = plan.view_aliases
    gemm_overrides = plan.gemm_overrides
    residual_adds = plan.residual_adds
    body_lines: list[str] = []
    if arena.slots:
        body_lines.append(f"{indent}  std::size_t arena_cursor = 0;")
    for slot, size_expr in enumerate(arena.sizes):
        body_lines += [
            f"{indent}  double* const s{slot} = arena + arena_cursor;",
            f"{indent}  (void)s{slot};",
            f"{indent}  arena_cursor = checked_add(arena_cursor, {size_expr});",
        ]
    names: dict[Node, str] = {}
    for idx, node in enumerate(nodes):
        if node.op == "input":
            names[node] = f"inputs.{node.attrs['name']}"
        elif node in absorbed:
            continue
        elif node in view_aliases:
            names[node] = names[view_aliases[node]]
        else:
            names[node] = f"s{arena.node_slots[idx]}"
    for idx in range(start_idx, stop_idx):
        node = nodes[idx]
        if node.op == "input" or node in absorbed:
            continue
        if node in view_aliases:
            if node.op == "reshape":
                src = node.inputs[0]
                src_size = _spec_size(src.spec, shape_spec, checked=True)
                size = _spec_size(node.spec, shape_spec, checked=True)
                body_lines.append(
                    f'{indent}  if ({src_size} != {size}) throw std::invalid_argument("AOT CUDA reshape mismatch");'
                )
            continue
        stmts = (
            _emit_cuda_fused_group(
                groups[node],
                idx,
                kernel_prefix,
                names[node],
                names,
                shape_spec,
                kernels,
                residual_add=residual_adds.get(node),
            )
            if node in groups
            else _emit_cuda_node(
                node,
                idx,
                kernel_prefix,
                names[node],
                names,
                shape_spec,
                kernels,
                gemm_override=gemm_overrides.get(node),
                residual_add=residual_adds.get(node),
            )
        )
        for stmt in stmts:
            body_lines.append(indent + stmt)
    return body_lines, names


def emit_runtime_aot_cuda_split(
    functions: Iterable[RuntimeAotFunction],
    shape_spec: RuntimeShapeSpec,
    *,
    namespace: str,
    header_include: str,
    shard_count: int,
    banner: str = "Generated by generativeqc_compiler.tensor.runtime_aot; do not edit.",
    fuse_elementwise: bool = True,
    cross_size_reuse: bool = True,
) -> tuple[str, tuple[str, ...]]:
    """Emit a compact declaration header plus ``shard_count`` parallel CUDA ``.cu`` TUs.

    When a single specialization-free function dominates a shard (exceeding both
    600 compute nodes and 1.35x the mean per-shard node budget), its sequential
    arena-backed kernel sequence is split into two balanced stages across
    separate ``.cu`` TUs to avoid quadratic ``cicc``/``ptxas`` compile blowup
    while preserving the exact public signature, arena layout, and execution order.
    """
    fn_list = tuple(functions)
    if not fn_list:
        raise ValueError("at least one RuntimeAotFunction is required")
    if shard_count < 1:
        raise ValueError(f"shard_count must be >= 1, got {shard_count}")
    _validate_aot_bundle(fn_list, shape_spec)

    header_lines = [
        f"// {banner}",
        "#pragma once",
        "#include <algorithm>",
        "#include <cstddef>",
        "#include <cstdint>",
        "#include <cublas_v2.h>",
        "#include <cuda_runtime.h>",
        "#include <initializer_list>",
        "#include <limits>",
        "#include <mutex>",
        "#include <stdexcept>",
        *_emit_cublas_scope_decls(),
        *_common_preamble(namespace, include_scaled_bilinear=False),
    ]
    emitted_structs: set[str] = set()
    prepared_by_name: dict[
        str,
        tuple[
            RuntimeAotFunction,
            str,
            str,
            tuple[str, ...],
            _PreparedProgramPlan,
            dict[str, _PreparedProgramPlan],
        ],
    ] = {}
    for fn in fn_list:
        in_struct = fn.inputs_struct or f"{fn.name}_Inputs"
        out_struct = fn.outputs_struct or f"{fn.name}_Outputs"
        outputs = tuple(fn.program.outputs)
        if in_struct not in emitted_structs:
            emitted_structs.add(in_struct)
            header_lines += [
                f"struct {in_struct} {{",
                *_input_field_decls(fn.program),
                "};",
            ]
        if out_struct not in emitted_structs:
            emitted_structs.add(out_struct)
            header_lines += [
                f"struct {out_struct} {{",
                *(f"  const double* {name}{{}};" for name in outputs),
                "};",
            ]
        main_plan = _plan_runtime_program(
            fn.program,
            shape_spec,
            fuse_elementwise=fuse_elementwise,
            cross_size_reuse=cross_size_reuse,
        )
        arena = main_plan.arena
        spec_plans: dict[str, _PreparedProgramPlan] = {}
        spec_arenas: dict[str, SymbolicArenaPlan] = {}
        for spec in fn.specializations:
            s_plan = _plan_runtime_program(
                spec.program,
                shape_spec,
                fuse_elementwise=fuse_elementwise,
                cross_size_reuse=cross_size_reuse,
            )
            spec_plans[spec.suffix] = s_plan
            spec_arenas[spec.suffix] = s_plan.arena
        header_lines.append(
            f'inline constexpr char k_{fn.name}_equation_hash[] = "{fn.program.logical_hash}";'
        )
        header_lines.append(
            f'inline constexpr char k_{fn.name}_arena_identity[] = "{arena.identity}";'
        )
        for spec in fn.specializations:
            s_arena = spec_arenas[spec.suffix]
            header_lines.append(
                f'inline constexpr char k_{fn.name}_{spec.suffix}_equation_hash[] = "{spec.program.logical_hash}";'
            )
            header_lines.append(
                f'inline constexpr char k_{fn.name}_{spec.suffix}_arena_identity[] = "{s_arena.identity}";'
            )
        header_lines += _emit_work_query(fn, shape_spec)
        header_lines += _emit_arena_query(fn, arena, spec_arenas, shape_spec)
        header_lines += [
            f"{out_struct} run_{fn.name}_cuda({shape_spec.dim_params()},",
            f"    const {in_struct}& inputs, double* arena, std::size_t arena_elements,",
            "    cublasHandle_t handle, cudaStream_t stream = nullptr, int* device_nonfinite_flag = nullptr);",
        ]
        prepared_by_name[fn.name] = (
            fn,
            in_struct,
            out_struct,
            outputs,
            main_plan,
            spec_plans,
        )
    header_lines.append(f"}}  // namespace {namespace}")

    # Build shardable work units, splitting any dominant specialization-free
    # function across two sequential arena-backed stages when shard_count >= 2.
    total_nodes = sum(
        sum(len(prog.live_nodes) for prog in fn.all_programs()) for fn in fn_list
    )
    split_threshold = max(600, int(1.35 * total_nodes / shard_count))
    # Each unit is (order_key, weight, kind, fn_name, mid_idx) where kind is
    # "whole", "stage0", or "stage1".
    units: list[tuple[int, int, str, str, int]] = []
    order_seq = 0
    for fn in fn_list:
        _, _, _, _, main_plan, _ = prepared_by_name[fn.name]
        nodes = main_plan.nodes
        absorbed = (
            frozenset() if main_plan.fusion is None else main_plan.fusion.absorbed
        )
        compute_indices = [
            i
            for i, n in enumerate(nodes)
            if n.op != "input" and n not in absorbed and n not in main_plan.view_aliases
        ]
        if (
            shard_count >= 2
            and not fn.specializations
            and len(compute_indices) > split_threshold
        ):
            mid = compute_indices[len(compute_indices) // 2]
            w0 = len(compute_indices) // 2
            w1 = len(compute_indices) - w0
            units.append((order_seq, w0, "stage0", fn.name, mid))
            order_seq += 1
            units.append((order_seq, w1, "stage1", fn.name, mid))
            order_seq += 1
        else:
            weight = sum(len(prog.live_nodes) for prog in fn.all_programs())
            units.append((order_seq, weight, "whole", fn.name, 0))
            order_seq += 1

    if shard_count > len(units):
        raise ValueError(
            f"shard_count ({shard_count}) exceeds work unit count ({len(units)})"
        )
    unit_order = sorted(range(len(units)), key=lambda i: (-units[i][1], units[i][0]))
    loads = [0] * shard_count
    buckets: list[list[int]] = [[] for _ in range(shard_count)]
    for idx in unit_order:
        target = min(range(shard_count), key=lambda s: (loads[s], s))
        buckets[target].append(idx)
        loads[target] += units[idx][1]

    def _slice_uses_scaled_bilinear(
        plan: _PreparedProgramPlan, slice_nodes: Sequence[Node]
    ) -> bool:
        absorbed = frozenset() if plan.fusion is None else plan.fusion.absorbed
        groups = {} if plan.fusion is None else plan.fusion.groups
        for node in slice_nodes:
            if node in absorbed:
                continue
            members = groups[node].members if node in groups else (node,)
            if any(m.op == "scaled_bilinear" for m in members):
                return True
        return False

    dim_args = ", ".join(shape_spec.dimensions)
    shards: list[str] = []
    for shard_idx, bucket in enumerate(buckets):
        shard_units = [units[i] for i in sorted(bucket)]
        shard_has_scaled = False
        kernels: list[str] = []
        body_lines: list[str] = []
        for _, _, kind, fn_name, mid in shard_units:
            fn, in_struct, out_struct, outputs, main_plan, spec_plans = (
                prepared_by_name[fn_name]
            )
            nodes = main_plan.nodes
            if kind == "stage0":
                if _slice_uses_scaled_bilinear(main_plan, nodes[:mid]):
                    shard_has_scaled = True
                slice_lines, _ = _emit_cuda_stage_slice(
                    main_plan, fn.name, shape_spec, kernels, 0, mid
                )
                body_lines += [
                    f"void _run_{fn.name}_stage0_cuda({shape_spec.dim_params()},",
                    f"    const {in_struct}& inputs, double* arena,",
                    "    cublasHandle_t handle, cudaStream_t stream, generativeqc::tensor::detail::CublasExecutionScope& cublas_scope) {",
                    "  (void)handle;",
                    "  (void)stream;",
                    "  (void)cublas_scope;",
                    *shape_spec.derived_decls(),
                    *slice_lines,
                    "}",
                ]
                continue
            if kind == "stage1":
                if _slice_uses_scaled_bilinear(main_plan, nodes[mid:]):
                    shard_has_scaled = True
                inputs = _ordered_inputs(fn.program)
                input_nodes = {
                    n.attrs["name"]: n for n in fn.program.live_nodes if n.op == "input"
                }
                input_checks = [
                    f'  if ({_spec_size(input_nodes[name].spec, shape_spec, checked=True)} && !inputs.{name}) throw std::invalid_argument("null AOT CUDA input {name}");'
                    for name in inputs
                ]
                slice_lines, names = _emit_cuda_stage_slice(
                    main_plan, fn.name, shape_spec, kernels, mid, len(nodes)
                )
                body_lines += [
                    f"void _run_{fn.name}_stage0_cuda({shape_spec.dim_params()},",
                    f"    const {in_struct}& inputs, double* arena,",
                    "    cublasHandle_t handle, cudaStream_t stream, generativeqc::tensor::detail::CublasExecutionScope& cublas_scope);",
                    f"{out_struct} run_{fn.name}_cuda({shape_spec.dim_params()},",
                    f"    const {in_struct}& inputs, double* arena, std::size_t arena_elements,",
                    "    cublasHandle_t handle, cudaStream_t stream, int* device_nonfinite_flag) {",
                    *shape_spec.runtime_check_stmts(),
                    *fn.runtime_check_stmts(),
                    *shape_spec.derived_decls(),
                    f"  const std::size_t required = {fn.name}_arena_elements({dim_args});",
                    '  if (required && !arena) throw std::invalid_argument("null AOT CUDA arena");',
                    '  if (arena_elements < required) throw std::length_error("AOT CUDA arena too small");',
                    '  if (!handle) throw std::invalid_argument("null cuBLAS handle");',
                    "  generativeqc::tensor::detail::CublasExecutionScope cublas_scope;",
                    "  (void)cublas_scope;",
                    *input_checks,
                    f"  _run_{fn.name}_stage0_cuda({dim_args}, inputs, arena, handle, stream, cublas_scope);",
                    *slice_lines,
                    "  if (device_nonfinite_flag) {",
                ]
                for out_node in fn.program.outputs.values():
                    out_sz = _spec_size(out_node.spec, shape_spec, checked=True)
                    body_lines.append(
                        f'    if ({out_sz}) {{ audit_finite_kernel<<<cuda_grid({out_sz}), 256, 0, stream>>>({names[out_node]}, {out_sz}, device_nonfinite_flag); check_cuda_call(cudaGetLastError(), "AOT CUDA audit"); }}'
                    )
                ret_fields = ", ".join(
                    names[fn.program.outputs[name]]
                    if name in fn.program.outputs
                    else "nullptr"
                    for name in outputs
                )
                body_lines += [
                    "  }",
                    f"  return {out_struct}{{{ret_fields}}};",
                    "}",
                ]
                continue

            if any(
                node.op == "scaled_bilinear"
                for prog in fn.all_programs()
                for node in _execution_nodes(prog)
            ):
                shard_has_scaled = True
            body_lines += [
                f"{out_struct} run_{fn.name}_cuda({shape_spec.dim_params()},",
                f"    const {in_struct}& inputs, double* arena, std::size_t arena_elements,",
                "    cublasHandle_t handle, cudaStream_t stream, int* device_nonfinite_flag) {",
                *shape_spec.runtime_check_stmts(),
                *fn.runtime_check_stmts(),
                *shape_spec.derived_decls(),
                f"  const std::size_t required = {fn.name}_arena_elements({dim_args});",
                '  if (required && !arena) throw std::invalid_argument("null AOT CUDA arena");',
                '  if (arena_elements < required) throw std::length_error("AOT CUDA arena too small");',
                '  if (!handle) throw std::invalid_argument("null cuBLAS handle");',
                "  generativeqc::tensor::detail::CublasExecutionScope cublas_scope;",
                "  (void)cublas_scope;",
            ]
            for spec in fn.specializations:
                s_plan = spec_plans[spec.suffix]
                body_lines.append(f"  if ({spec.condition}) {{")
                body_lines += _emit_cuda_program_body(
                    spec.program,
                    s_plan,
                    f"{fn.name}_{spec.suffix}",
                    out_struct,
                    outputs,
                    shape_spec,
                    kernels,
                    indent="  ",
                )
                body_lines.append("  }")
            body_lines += _emit_cuda_program_body(
                fn.program,
                main_plan,
                fn.name,
                out_struct,
                outputs,
                shape_spec,
                kernels,
            )
            body_lines.append("}")
        src_lines = [
            f"// {banner} (CUDA shard {shard_idx + 1}/{shard_count})",
            "#include <cmath>",
            "#include <mutex>",
            f'#include "{header_include}"',
            f"namespace {namespace} {{",
            *_emit_cuda_helpers(include_scaled_bilinear=shard_has_scaled),
            *kernels,
            *body_lines,
            f"}}  // namespace {namespace}",
        ]
        shards.append("\n".join(src_lines) + "\n")
    return "\n".join(header_lines) + "\n", tuple(shards)
