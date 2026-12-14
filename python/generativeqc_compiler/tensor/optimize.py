"""Conservative, individually testable rewrites of an immutable definition.

No reassociation, symmetry inference, spin conversion, contraction planning,
or AD occurs here. The original Program remains the mathematical reference.
"""

from __future__ import annotations

import hashlib
import itertools
import math
import struct
import typing
from collections import defaultdict
from dataclasses import replace
from fractions import Fraction

from generativeqc_compiler.common.liveness import EffectKind
from generativeqc_compiler.common.pass_manager import PassManager, PassStage
from generativeqc_compiler.common.value_numbering import (
    ValueNumberingDiagnostics,
    ValueNumberTable,
)

from .complexity import analyze_complexity, reassociate_einsums
from .ir import PRIMITIVES, Node, _infer, constant
from .precision import precision_execution_contracts, remap_precision_execution
from .program import Program, hash_node
from .types import spec_to_payload

PASSES = (
    "dead_nodes",
    "identity_transposes",
    "view_canonicalization",
    "algebraic_canonicalization",
    "contraction_canonicalization",
    "exact_cse",
    "scalar_constants",
)

_MAX_SYMMETRY_RANK = 8
_MAX_SYMMETRY_GROUP_SIZE = 64
_MAX_EINSUM_SYM_PRODUCT = 256


def _constant_values(node: Node) -> tuple[Fraction, ...] | None:
    if node.op != "constant":
        return None
    return tuple(Fraction(*pair) for pair in node.attrs["values"])


def _round_fp(value: Fraction | float, dtype: str) -> float:
    """Round one scalar exactly at the declared TensorIR storage precision."""

    converted = float(value)
    if dtype == "float64":
        return converted
    if dtype == "float32":
        return struct.unpack("=f", struct.pack("=f", converted))[0]
    raise ValueError("constant folding supports floating TensorIR values only")


def _fp_bytes(value: float, dtype: str) -> bytes:
    return struct.pack("=d" if dtype == "float64" else "=f", value)


def _constant_fp_values(node: Node) -> tuple[float, ...]:
    values = _constant_values(node)
    assert values is not None
    return tuple(_round_fp(value, node.spec.dtype) for value in values)


def _evaluate_constant_node_fp(node: Node) -> tuple[bytes, ...] | None:
    """Evaluate one constant-only primitive without importing NumPy/interpreter.

    Every multiply/add/divide is rounded at the node dtype, matching the
    interpreter's ordinary float32/float64 storage semantics closely enough for
    the existing bitwise fold guard. Unsupported/non-finite conversions simply
    keep the original graph.
    """

    if node.spec.dtype not in ("float32", "float64"):
        return None
    try:
        columns = [_constant_fp_values(child) for child in node.inputs]
        values: list[float] = []
        for index in range(node.spec.size):
            if node.op == "add":
                value = _round_fp(0.0, node.spec.dtype)
                for pair, column in zip(
                    node.attrs["coefficients"], columns, strict=True
                ):
                    coefficient = _round_fp(Fraction(*pair), node.spec.dtype)
                    term = _round_fp(
                        coefficient * column[index],
                        node.spec.dtype,
                    )
                    value = _round_fp(value + term, node.spec.dtype)
            elif node.op == "multiply":
                value = _round_fp(
                    columns[0][index] * columns[1][index],
                    node.spec.dtype,
                )
            elif node.op == "divide":
                denominator = columns[1][index]
                if denominator == 0.0:
                    return None
                value = _round_fp(
                    columns[0][index] / denominator,
                    node.spec.dtype,
                )
            else:
                return None
            values.append(value)
        return tuple(_fp_bytes(value, node.spec.dtype) for value in values)
    except (OverflowError, ValueError):
        return None


def _fold(node: Node) -> Node:
    if node.op not in ("add", "multiply", "divide") or any(
        n.op != "constant" for n in node.inputs
    ):
        return node
    values = [_constant_values(n) for n in node.inputs]
    assert all(value is not None for value in values)
    columns = typing.cast("list[tuple[Fraction, ...]]", values)
    if node.op == "add":
        coefficients = tuple(Fraction(*pair) for pair in node.attrs["coefficients"])
        result = tuple(
            sum(
                (
                    coefficient * column[index]
                    for coefficient, column in zip(coefficients, columns, strict=True)
                ),
                Fraction(0),
            )
            for index in range(node.spec.size)
        )
    elif node.op == "multiply":
        result = tuple(
            columns[0][index] * columns[1][index] for index in range(node.spec.size)
        )
    elif all(columns[1][index] for index in range(node.spec.size)):
        result = tuple(
            columns[0][index] / columns[1][index] for index in range(node.spec.size)
        )
    else:
        return node  # Preserve the original division-by-zero diagnostic.
    candidate = constant(
        result,
        replace(
            node.spec,
            role="constant",
            differentiable=False,
            symmetries=(),
        ),
    )

    before = _evaluate_constant_node_fp(node)
    if before is None:
        return node
    try:
        after = tuple(
            _fp_bytes(_round_fp(value, node.spec.dtype), node.spec.dtype)
            for value in result
        )
    except (OverflowError, ValueError):
        return node
    return candidate if before == after else node


def _is_literal_one(node: Node) -> bool:
    values = _constant_values(node)
    return values is not None and all(value == 1 for value in values)


def _same_value_type(result: Node, value: Node) -> bool:
    """Allow identity removal only when all semantics except SSA role agree."""
    return replace(value.spec, role=result.spec.role) == result.spec


def _fraction_pair(value: Fraction) -> tuple[int, int]:
    return (value.numerator, value.denominator)


def _canonicalize_algebra(node: Node) -> Node:
    """Apply IEEE-safe algebraic identities without reassociation."""
    if node.op == "multiply":
        left, right = node.inputs
        if _is_literal_one(left) and _same_value_type(node, right):
            return right
        if _is_literal_one(right) and _same_value_type(node, left):
            return left
    if node.op == "divide":
        numerator, denominator = node.inputs
        if _is_literal_one(denominator) and _same_value_type(node, numerator):
            return numerator
    return node


def _symmetry_group(
    symmetries: tuple[typing.Any, ...], rank: int
) -> dict[tuple[int, ...], int]:
    """Return the bounded signed permutation group generated by declared symmetries.

    Each entry ``perm -> sign`` represents ``T = sign * transpose(T, perm)``.
    Returns only the identity permutation if the rank/group exceeds static
    bounds or if generators derive contradictory signs (fail-closed).
    """
    identity = tuple(range(rank))
    if not symmetries or rank > _MAX_SYMMETRY_RANK:
        return {identity: 1}
    seen: dict[tuple[int, ...], int] = {identity: 1}
    queue: list[tuple[int, ...]] = [identity]
    while queue:
        current = queue.pop()
        current_sign = seen[current]
        for symmetry in symmetries:
            nxt = tuple(current[index] for index in symmetry.permutation)
            nxt_sign = current_sign * symmetry.sign
            existing = seen.get(nxt)
            if existing is not None:
                if existing != nxt_sign:
                    return {identity: 1}
                continue
            seen[nxt] = nxt_sign
            if len(seen) > _MAX_SYMMETRY_GROUP_SIZE:
                return {identity: 1}
            queue.append(nxt)
    return seen


def _alpha_normalize_einsum(
    labels: tuple[tuple[int, ...], ...], output: tuple[int, ...]
) -> tuple[tuple[tuple[int, ...], ...], tuple[int, ...]]:
    """Canonicalize integer einsum labels by first occurrence across inputs."""
    mapping: dict[int, int] = {}
    nxt = 0
    norm_labels = []
    for operand_labels in labels:
        row = []
        for label in operand_labels:
            if label not in mapping:
                mapping[label] = nxt
                nxt += 1
            row.append(mapping[label])
        norm_labels.append(tuple(row))
    norm_output = tuple(mapping[label] for label in output)
    return tuple(norm_labels), norm_output


def _unwrap_transpose_operand(
    inp: Node,
    lbl: tuple[int, ...],
    contracts: typing.Mapping[Node, typing.Any],
) -> tuple[Node, tuple[int, ...], bool]:
    """Fold pure transpose views into an einsum operand's integer labels."""
    cur = inp
    cur_lbl = lbl
    folded = False
    while cur.op == "transpose" and contracts.get(cur) is None:
        axes = cur.attrs["axes"]
        remapped = [0] * len(axes)
        for new_pos, old_pos in enumerate(axes):
            remapped[old_pos] = cur_lbl[new_pos]
        cur = cur.inputs[0]
        cur_lbl = tuple(remapped)
        folded = True
    return cur, cur_lbl, folded


_MAX_LIFTED_RATIONAL_BITS = 4096


def _is_representable_fraction(value: Fraction, dtype: str) -> bool:
    """Return whether an exact rational converts cleanly at ``dtype`` without overflow/underflow."""
    if (
        value.numerator.bit_length() > _MAX_LIFTED_RATIONAL_BITS
        or value.denominator.bit_length() > _MAX_LIFTED_RATIONAL_BITS
    ):
        return False
    try:
        as_float = float(value)
    except OverflowError:
        return False
    if not math.isfinite(as_float):
        return False
    if dtype == "float32":
        try:
            packed = struct.pack("!f", as_float)
        except OverflowError:
            return False
        converted = struct.unpack("!f", packed)[0]
        if not math.isfinite(converted):
            return False
        return value == 0 or converted != 0.0
    return value == 0 or as_float != 0.0


def _safe_multiply_fraction(lhs: Fraction, rhs: Fraction) -> Fraction | None:
    """Multiply two exact rationals within the bounded bit-length budget."""
    if (
        lhs.numerator.bit_length() + rhs.numerator.bit_length()
        > _MAX_LIFTED_RATIONAL_BITS
        or lhs.denominator.bit_length() + rhs.denominator.bit_length()
        > _MAX_LIFTED_RATIONAL_BITS
    ):
        return None
    return lhs * rhs


def _reduction_order(
    labels: tuple[tuple[int, ...], ...],
    output: tuple[int, ...],
) -> tuple[int, ...]:
    """Return contracted (non-output) labels in order of first occurrence."""
    out_set = set(output)
    seen: set[int] = set()
    order: list[int] = []
    for word in labels:
        for label in word:
            if label not in out_set and label not in seen:
                seen.add(label)
                order.append(label)
    return tuple(order)


def _einsum_label_extents(
    inputs: tuple[Node, ...],
    labels: tuple[tuple[int, ...], ...],
) -> dict[int, int]:
    """Map each einsum integer label to its concrete axis extent."""
    extents: dict[int, int] = {}
    for inp, lbl in zip(inputs, labels, strict=True):
        for label, dim in zip(lbl, inp.spec.shape, strict=True):
            extents[label] = dim
    return extents


def _gemm_label_groups(
    labels: tuple[tuple[int, ...], ...],
    output: tuple[int, ...],
) -> (
    tuple[
        tuple[int, ...],
        tuple[int, ...],
        tuple[int, ...],
        tuple[int, ...],
        tuple[int, ...],
        tuple[int, ...],
    ]
    | None
):
    """Extract (a, b, batch, m, n, k) for a binary GEMM-shaped einsum, or None."""
    if len(labels) != 2:
        return None
    a, b = labels
    if (
        len(set(a)) != len(a)
        or len(set(b)) != len(b)
        or len(set(output)) != len(output)
    ):
        return None
    set_a = set(a)
    set_b = set(b)
    set_out = set(output)
    if not set_out.issubset(set_a | set_b):
        return None
    batch = tuple(x for x in a if x in set_b and x in set_out)
    k = tuple(x for x in a if x in set_b and x not in set_out)
    m = tuple(x for x in a if x not in set_b and x in set_out)
    n = tuple(x for x in b if x not in set_a and x in set_out)
    if (
        not m
        or not n
        or not k
        or len(a) != len(batch) + len(m) + len(k)
        or len(b) != len(batch) + len(n) + len(k)
    ):
        return None
    return a, b, batch, m, n, k


def _is_packed_gemm_labels(
    labels: tuple[tuple[int, ...], ...],
    output: tuple[int, ...],
) -> bool:
    """Return whether binary einsum labels are directly lowerable to packed/batched GEMM."""
    groups = _gemm_label_groups(labels, output)
    if groups is None:
        return False
    a, b, batch, m, n, k = groups
    return (
        output == batch + m + n
        and a in (batch + m + k, batch + k + m)
        and b in (batch + k + n, batch + n + k)
    )


def _is_direct_gemm_layout_labels(
    labels: tuple[tuple[int, ...], ...],
    output: tuple[int, ...],
    *,
    extents: typing.Mapping[int, int] | None = None,
) -> bool:
    """Return whether binary einsum labels qualify for direct or direct-swap GEMM.

    When ``extents`` is supplied, singleton axes (extent 1) are ignored when
    checking physical contiguity, matching ``cuda_gemm.direct_gemm_kind``.
    """
    groups = _gemm_label_groups(labels, output)
    if groups is None:
        return False
    a, b, batch, m, n, k = groups
    if extents is not None:
        ext = extents

        def _norm(seq: tuple[int, ...]) -> tuple[int, ...]:
            return tuple(x for x in seq if ext.get(x, 2) != 1)

        a_n = _norm(a)
        b_n = _norm(b)
        out_n = _norm(output)
        batch_n = _norm(batch)
        m_n = _norm(m)
        n_n = _norm(n)
        k_n = _norm(k)
        return (
            out_n in (batch_n + m_n + n_n, batch_n + n_n + m_n)
            and a_n in (batch_n + m_n + k_n, batch_n + k_n + m_n)
            and b_n in (batch_n + k_n + n_n, batch_n + n_n + k_n)
        )
    return (
        output in (batch + m + n, batch + n + m)
        and a in (batch + m + k, batch + k + m)
        and b in (batch + k + n, batch + n + k)
    )


def _is_packed_gemm(node: Node) -> bool:
    """Return whether a binary einsum is directly lowerable to packed/batched BLAS GEMM."""
    if node.op != "einsum" or len(node.inputs) != 2:
        return False
    return _is_packed_gemm_labels(node.attrs["labels"], node.attrs["output"])


def _is_direct_gemm_layout(node: Node) -> bool:
    """Return whether a binary einsum qualifies for direct or direct-swap CUDA GEMM."""
    if node.op != "einsum" or len(node.inputs) != 2:
        return False
    extents = _einsum_label_extents(node.inputs, node.attrs["labels"])
    return _is_direct_gemm_layout_labels(
        node.attrs["labels"], node.attrs["output"], extents=extents
    )


def _eliminate_sym_transposes(
    program: Program,
    contracts: typing.Mapping[Node, typing.Any],
    *,
    allow_symmetry_rewrites: bool = False,
) -> Program:
    """Fold layout-safe multi-use transposes and (if opted in) symmetry-identity transposes."""
    pinned: set[Node] = set(program.outputs.values()) | set(program.definitions)
    consumers: dict[Node, list[Node]] = defaultdict(list)
    for node in program.nodes:
        for child in node.inputs:
            consumers[child].append(node)

    def _folding_preserves_gemm_and_order(transpose_node: Node, consumer: Node) -> bool:
        was_packed = _is_packed_gemm(consumer)
        was_direct = _is_direct_gemm_layout(consumer)
        new_inputs = list(consumer.inputs)
        new_labels = list(consumer.attrs["labels"])
        for idx, (inp, lbl) in enumerate(zip(new_inputs, new_labels, strict=True)):
            if inp is transpose_node:
                src, remapped, did_fold = _unwrap_transpose_operand(inp, lbl, contracts)
                if did_fold:
                    new_inputs[idx] = src
                    new_labels[idx] = remapped
        # In exact mode, never fold a transpose that changes multi-axis
        # contraction traversal order.
        if not allow_symmetry_rewrites and _reduction_order(
            tuple(new_labels), consumer.attrs["output"]
        ) != _reduction_order(consumer.attrs["labels"], consumer.attrs["output"]):
            return False
        if not was_packed and not was_direct:
            return True
        norm_labels, norm_output = _alpha_normalize_einsum(
            tuple(new_labels), consumer.attrs["output"]
        )
        if was_packed and not _is_packed_gemm_labels(norm_labels, norm_output):
            return False
        new_extents = _einsum_label_extents(tuple(new_inputs), norm_labels)
        return not (
            was_direct
            and not _is_direct_gemm_layout_labels(
                norm_labels, norm_output, extents=new_extents
            )
        )

    def should_fold_multi_use_transpose(node: Node) -> bool:
        if node.op != "transpose" or node in pinned or contracts.get(node) is not None:
            return False
        node_consumers = consumers.get(node, ())
        return (
            len(node_consumers) >= 2
            and all(
                c.op == "einsum" and contracts.get(c) is None for c in node_consumers
            )
            # Never unfold an intentional packed/direct-swap GEMM-packing
            # transpose or reorder multi-axis reduction traversal in exact mode.
            and all(_folding_preserves_gemm_and_order(node, c) for c in node_consumers)
        )

    replacements: dict[Node, Node] = {}
    changed = False
    for node in program.nodes:
        inputs = tuple(replacements[child] for child in node.inputs)
        updated = node
        if inputs != node.inputs:
            spec = _infer(node.op, inputs, node.attrs, node.spec)
            updated = Node(node.op, inputs, spec, node.attributes)

        if (
            allow_symmetry_rewrites
            and updated.op == "transpose"
            and contracts.get(node) is None
            and contracts.get(updated.inputs[0]) is None
        ):
            src = updated.inputs[0]
            axes = updated.attrs["axes"]
            if src.spec.symmetries:
                group = _symmetry_group(src.spec.symmetries, len(axes))
                if group.get(axes) == 1 and spec_to_payload(
                    replace(src.spec, role=updated.spec.role), logical=True
                ) == spec_to_payload(updated.spec, logical=True):
                    updated = src
                    changed = True
        elif updated.op == "einsum" and contracts.get(node) is None:
            new_inputs = list(updated.inputs)
            new_labels = list(updated.attrs["labels"])
            folded = False
            for idx, (inp, lbl) in enumerate(zip(new_inputs, new_labels, strict=True)):
                if should_fold_multi_use_transpose(inp):
                    src, remapped, did_fold = _unwrap_transpose_operand(
                        inp, lbl, contracts
                    )
                    if did_fold:
                        new_inputs[idx] = src
                        new_labels[idx] = remapped
                        folded = True
            if folded:
                norm_labels, norm_output = _alpha_normalize_einsum(
                    tuple(new_labels), updated.attrs["output"]
                )
                attrs = (
                    ("coefficient", updated.attrs["coefficient"]),
                    ("labels", norm_labels),
                    ("output", norm_output),
                )
                spec = _infer("einsum", tuple(new_inputs), dict(attrs), updated.spec)
                updated = Node("einsum", tuple(new_inputs), spec, attrs)
                changed = True

        replacements[node] = updated

    if not changed:
        return program
    outputs = {name: replacements[n] for name, n in program.outputs.items()}
    definitions = tuple(replacements[n] for n in program.definitions)
    return Program(
        outputs,
        definitions,
        remap_precision_execution(program, replacements, outputs, definitions),
    )


def _canonical_einsum_signature(
    node: Node,
    hashes: typing.Mapping[Node, str],
    contracts: typing.Mapping[Node, typing.Any],
    *,
    allow_symmetry_rewrites: bool = False,
) -> tuple[
    tuple[typing.Any, ...],
    tuple[Node, ...],
    tuple[tuple[int, ...], ...],
    tuple[int, ...],
    int,
]:
    """Compute the canonical equivalence key and form for one einsum.

    Unwraps pure transpose operands, optionally consults declared
    ``TensorSpec.symmetries`` (never inferred from shape; gated behind explicit
    algebraic opt-in because interpreter symmetry validation is tolerance-based),
    applies exact real binary commutativity, and returns
    ``(key, ordered_inputs, norm_labels, norm_output, total_sign)``.
    """
    unwrapped_inputs: list[Node] = []
    unwrapped_labels: list[tuple[int, ...]] = []
    for inp, lbl in zip(node.inputs, node.attrs["labels"], strict=True):
        src, remapped, _ = _unwrap_transpose_operand(inp, lbl, contracts)
        unwrapped_inputs.append(src)
        unwrapped_labels.append(remapped)

    inputs = tuple(unwrapped_inputs)
    labels = tuple(unwrapped_labels)
    output: tuple[int, ...] = node.attrs["output"]

    orig_reduction = _reduction_order(node.attrs["labels"], output)
    if (
        not allow_symmetry_rewrites
        and _reduction_order(labels, output) != orig_reduction
    ):
        # Unwrapping a transpose operand would alter multi-axis reduction
        # traversal order; keep the original operands in exact mode.
        inputs = node.inputs
        labels = node.attrs["labels"]

    operand_options: list[list[tuple[tuple[int, ...], int]]] = []
    total_combinations = 1
    for inp, lbl in zip(inputs, labels, strict=True):
        if (
            allow_symmetry_rewrites
            and inp.spec.symmetries
            and len(lbl) <= _MAX_SYMMETRY_RANK
        ):
            group = _symmetry_group(inp.spec.symmetries, len(lbl))
            by_label: dict[tuple[int, ...], int] = {}
            consistent = True
            for perm, sign in group.items():
                permuted = tuple(lbl[p] for p in perm)
                prev = by_label.get(permuted)
                if prev is not None and prev != sign:
                    consistent = False
                    break
                by_label[permuted] = sign
            options = list(by_label.items()) if consistent else [(lbl, 1)]
        else:
            options = [(lbl, 1)]
        if total_combinations * len(options) > _MAX_EINSUM_SYM_PRODUCT:
            options = [(lbl, 1)]
        total_combinations *= len(options)
        operand_options.append(options)

    orders: tuple[tuple[int, ...], ...] = (
        ((0, 1), (1, 0)) if len(inputs) == 2 else (tuple(range(len(inputs))),)
    )
    best_key: tuple[typing.Any, ...] | None = None
    best_choice_rank: tuple[int, tuple[typing.Any, ...]] | None = None
    best_choice: (
        tuple[tuple[Node, ...], tuple[tuple[int, ...], ...], tuple[int, ...], int]
        | None
    ) = None

    for order in orders:
        ordered_inputs = tuple(inputs[i] for i in order)
        ordered_hashes = tuple(hashes[inp] for inp in ordered_inputs)
        ordered_opts = [operand_options[i] for i in order]
        for combo in itertools.product(*ordered_opts):
            raw_labels = tuple(item[0] for item in combo)
            if (
                not allow_symmetry_rewrites
                and _reduction_order(raw_labels, output) != orig_reduction
            ):
                # In exact mode, skip operand swaps that reorder multi-axis
                # scalar reduction loops.
                continue
            sign = 1
            for item in combo:
                sign *= item[1]
            norm_labels, norm_output = _alpha_normalize_einsum(raw_labels, output)
            key = (
                spec_to_payload(node.spec, logical=True)["dtype"],
                spec_to_payload(node.spec, logical=True)["representation"],
                ordered_hashes,
                norm_labels,
                norm_output,
            )
            if best_key is None or key < best_key:
                best_key = key
            # Prefer a directly GEMM-packable (then direct-swap) representative
            # when available so merging equivalent contractions never degrades
            # a BLAS GEMM into a scalar loop due to hash sort order.
            cand_extents = _einsum_label_extents(ordered_inputs, norm_labels)
            gemm_tier = (
                0
                if _is_packed_gemm_labels(norm_labels, norm_output)
                else (
                    1
                    if _is_direct_gemm_layout_labels(
                        norm_labels, norm_output, extents=cand_extents
                    )
                    else 2
                )
            )
            choice_rank = (gemm_tier, key)
            if best_choice_rank is None or choice_rank < best_choice_rank:
                best_choice_rank = choice_rank
                best_choice = (ordered_inputs, norm_labels, norm_output, sign)

    assert best_key is not None and best_choice is not None
    return best_key, *best_choice


def _canonicalize_contractions(
    program: Program,
    *,
    allow_algebraic_rewrites: bool = False,
) -> Program:
    """Demand-driven contraction canonicalization for multi-member sharing.

    - Default exact mode (``allow_algebraic_rewrites=False``) performs only
      bit-exact rewrites: layout-safe multi-use pure transpose folding and
      exact-coefficient sharing modulo pure transpose views and binary
      commutativity.
    - Explicit algebraic mode (``allow_algebraic_rewrites=True``, enabled by
      ``reassociate_contractions=True`` or ``allow_algebraic_contraction_rewrites=True``)
      additionally enables declared ``TensorSpec.symmetries`` canonicalization
      and overflow-checked rational scalar-coefficient lifting.
    - Unique (singleton) einsums are never mutated, and packed/direct-swap GEMM
      layouts are preserved per member.
    """
    contracts = precision_execution_contracts(program)
    program = _eliminate_sym_transposes(
        program,
        contracts,
        allow_symmetry_rewrites=allow_algebraic_rewrites,
    )
    contracts = precision_execution_contracts(program)

    pinned: set[Node] = set(program.outputs.values()) | set(program.definitions)
    consumers: dict[Node, list[Node]] = defaultdict(list)
    for node in program.nodes:
        for child in node.inputs:
            consumers[child].append(node)

    _LINEAR_VIEWS = frozenset(("transpose", "reshape", "slice", "broadcast", "gather"))
    # Evaluate scale-liftability iteratively in reverse topological order so
    # deep view chains never recurse on the Python call stack.
    liftable: dict[Node, bool] = {}
    if allow_algebraic_rewrites:
        for node in reversed(program.nodes):
            if node in pinned or contracts.get(node) is not None:
                liftable[node] = False
                continue
            node_consumers = consumers.get(node)
            if not node_consumers:
                liftable[node] = False
                continue
            liftable[node] = all(
                contracts.get(consumer) is None
                and (
                    consumer.op in ("add", "einsum")
                    or (consumer.op in _LINEAR_VIEWS and liftable.get(consumer, False))
                )
                for consumer in node_consumers
            )

    # Pre-scan equivalence classes across the DAG using content-addressed hashes
    # so singleton contractions stay untouched.
    scan_hashes: dict[Node, str] = {}
    # Group by emitted canonical core form (dtype, repr, inputs, labels, output)
    # so capped symmetry searches can never approve a group whose members would
    # emit divergent representatives.
    form_members: dict[tuple[typing.Any, ...], list[Node]] = defaultdict(list)
    node_signature: dict[
        Node,
        tuple[
            tuple[typing.Any, ...],
            tuple[Node, ...],
            tuple[tuple[int, ...], ...],
            tuple[int, ...],
            int,
        ],
    ] = {}
    for node in program.nodes:
        scan_hashes[node] = hash_node(node, scan_hashes)
        if node.op == "einsum" and contracts.get(node) is None:
            sig = _canonical_einsum_signature(
                node,
                scan_hashes,
                contracts,
                allow_symmetry_rewrites=allow_algebraic_rewrites,
            )
            node_signature[node] = sig
            _, new_inputs, new_labels, new_output, _ = sig
            emitted_form_key = (
                sig[0][0],
                sig[0][1],
                tuple(scan_hashes[inp] for inp in new_inputs),
                new_labels,
                new_output,
            )
            form_members[emitted_form_key].append(node)

    def _group_preserves_direct_gemm(group: list[Node]) -> bool:
        for member in group:
            _, new_inputs, new_labels, new_output, _ = node_signature[member]
            if _is_packed_gemm(member) and not _is_packed_gemm_labels(
                new_labels, new_output
            ):
                return False
            new_extents = _einsum_label_extents(new_inputs, new_labels)
            if _is_direct_gemm_layout(member) and not _is_direct_gemm_layout_labels(
                new_labels, new_output, extents=new_extents
            ):
                return False
        return True

    def _validate_lifted_coefficients(
        candidate_lift_nodes: set[Node],
    ) -> set[Node]:
        """Prune any scale lift that exceeds rational bit budget or overflows/underflows consumer dtype."""
        if not candidate_lift_nodes:
            return set()
        active = set(candidate_lift_nodes)
        while active:
            propagated: dict[Node, tuple[Fraction, set[Node]]] = {}
            bad_sources: set[Node] = set()
            for node in program.nodes:
                if node in active:
                    _, _, _, _, total_sign = node_signature[node]
                    factor: Fraction | None = (
                        Fraction(*node.attrs["coefficient"]) * total_sign
                    )
                    sources: set[Node] = {node}
                    for orig_child in node.inputs:
                        child_info = propagated.get(orig_child)
                        if child_info is not None:
                            sources.update(child_info[1])
                            if factor is not None:
                                factor = _safe_multiply_fraction(factor, child_info[0])
                    if factor is None:
                        bad_sources.update(sources)
                    elif factor != 1 and factor != 0:
                        propagated[node] = (factor, sources)
                    continue
                if (
                    node.op in _LINEAR_VIEWS
                    and contracts.get(node) is None
                    and len(node.inputs) == 1
                    and node.inputs[0] in propagated
                ):
                    propagated[node] = propagated[node.inputs[0]]
                elif node.op == "add" and contracts.get(node) is None:
                    consumer_dtype = node.spec.dtype
                    for orig_child, pair in zip(
                        node.inputs, node.attrs["coefficients"], strict=True
                    ):
                        child_info = propagated.get(orig_child)
                        if child_info is not None:
                            combined = _safe_multiply_fraction(
                                Fraction(*pair), child_info[0]
                            )
                            if combined is None or not _is_representable_fraction(
                                combined, consumer_dtype
                            ):
                                bad_sources.update(child_info[1])
                elif node.op == "einsum" and contracts.get(node) is None:
                    consumer_dtype = node.spec.dtype
                    combined_e: Fraction | None = Fraction(*node.attrs["coefficient"])
                    contributing: set[Node] = set()
                    for orig_child in node.inputs:
                        child_info = propagated.get(orig_child)
                        if child_info is not None:
                            contributing.update(child_info[1])
                            if combined_e is not None:
                                combined_e = _safe_multiply_fraction(
                                    combined_e, child_info[0]
                                )
                    if contributing and (
                        combined_e is None
                        or not _is_representable_fraction(combined_e, consumer_dtype)
                    ):
                        bad_sources.update(contributing)
            if not bad_sources:
                return active
            active -= bad_sources
        return set()

    # Decide which nodes belong to a shareable multi-member equivalence class.
    # Two members can share directly if they have the same canonical signed
    # coefficient, OR (under explicit algebraic opt-in) if they can safely lift
    # their nonzero rational coefficients into add/einsum/linear-view consumers.
    def _has_distinct_members(group: list[Node]) -> bool:
        # Only rewrite when at least two syntactically distinct contractions
        # will be merged; already-identical nodes are merged by exact_cse
        # without perturbing operand order.
        return len({scan_hashes[member] for member in group}) >= 2

    candidate_lift_groups: list[tuple[list[Node], list[Node]]] = []
    canonicalize_nodes: set[Node] = set()
    for members in form_members.values():
        if not _has_distinct_members(members):
            continue
        by_signed_coeff: dict[Fraction, list[Node]] = defaultdict(list)
        liftable_members: list[Node] = []
        for member in members:
            _, _, _, _, total_sign = node_signature[member]
            signed_coeff = Fraction(*member.attrs["coefficient"]) * total_sign
            by_signed_coeff[signed_coeff].append(member)
            if allow_algebraic_rewrites and signed_coeff != 0 and liftable.get(member):
                liftable_members.append(member)
        for group in by_signed_coeff.values():
            if _has_distinct_members(group) and _group_preserves_direct_gemm(group):
                canonicalize_nodes.update(group)
        if not allow_algebraic_rewrites:
            continue
        if _has_distinct_members(liftable_members) and _group_preserves_direct_gemm(
            liftable_members
        ):
            candidate_lift_groups.append((liftable_members, liftable_members))
        elif len(liftable_members) == 1:
            unit_peers = [
                m
                for m in members
                if m is not liftable_members[0]
                and Fraction(*m.attrs["coefficient"]) * node_signature[m][4] == 1
            ]
            combined = [*unit_peers, liftable_members[0]]
            if (
                unit_peers
                and _has_distinct_members(combined)
                and _group_preserves_direct_gemm(combined)
            ):
                candidate_lift_groups.append((combined, [liftable_members[0]]))

    proposed_lifts: set[Node] = set()
    for _, lifted in candidate_lift_groups:
        proposed_lifts.update(lifted)
    safe_lifts = _validate_lifted_coefficients(proposed_lifts)
    lift_unit_nodes: set[Node] = set()
    for group, lifted in candidate_lift_groups:
        if all(node in safe_lifts for node in lifted):
            canonicalize_nodes.update(group)
            lift_unit_nodes.update(lifted)

    if not canonicalize_nodes:
        return program

    replacements: dict[Node, Node] = {}
    hashes: dict[Node, str] = {}
    lifted_factor: dict[Node, Fraction] = {}
    changed = False

    for node in program.nodes:
        inputs = tuple(replacements[child] for child in node.inputs)
        updated = node
        if inputs != node.inputs:
            spec = _infer(node.op, inputs, node.attrs, node.spec)
            updated = Node(node.op, inputs, spec, node.attributes)

        if (
            updated.op in _LINEAR_VIEWS
            and contracts.get(node) is None
            and len(node.inputs) == 1
            and node.inputs[0] in lifted_factor
        ):
            lifted_factor[node] = lifted_factor[node.inputs[0]]
        elif updated.op == "add" and contracts.get(node) is None:
            if any(orig_child in lifted_factor for orig_child in node.inputs):
                new_coeffs = tuple(
                    _fraction_pair(
                        Fraction(*pair) * lifted_factor.get(orig_child, Fraction(1))
                    )
                    for orig_child, pair in zip(
                        node.inputs, updated.attrs["coefficients"], strict=True
                    )
                )
                attrs = (("coefficients", new_coeffs),)
                spec = replace(
                    _infer("add", updated.inputs, dict(attrs), updated.spec),
                    symmetries=updated.spec.symmetries,
                )
                updated = Node("add", updated.inputs, spec, attrs)
                changed = True
        elif updated.op == "einsum" and contracts.get(node) is None:
            effective_coeff = Fraction(*updated.attrs["coefficient"])
            for orig_child in node.inputs:
                factor = lifted_factor.get(orig_child)
                if factor is not None:
                    effective_coeff *= factor
            if node in canonicalize_nodes:
                _, new_inputs, new_labels, new_output, total_sign = (
                    _canonical_einsum_signature(
                        updated,
                        hashes,
                        contracts,
                        allow_symmetry_rewrites=allow_algebraic_rewrites,
                    )
                )
                signed_coeff = effective_coeff * total_sign
                if node in lift_unit_nodes and signed_coeff != 1 and signed_coeff != 0:
                    lifted_factor[node] = signed_coeff
                    emitted_coeff = (1, 1)
                else:
                    emitted_coeff = _fraction_pair(signed_coeff)
                if (
                    new_inputs != updated.inputs
                    or new_labels != updated.attrs["labels"]
                    or new_output != updated.attrs["output"]
                    or emitted_coeff != updated.attrs["coefficient"]
                ):
                    attrs = (
                        ("coefficient", emitted_coeff),
                        ("labels", new_labels),
                        ("output", new_output),
                    )
                    spec = _infer("einsum", new_inputs, dict(attrs), updated.spec)
                    updated = Node("einsum", new_inputs, spec, attrs)
                    changed = True
            elif _fraction_pair(effective_coeff) != updated.attrs["coefficient"]:
                attrs = (
                    ("coefficient", _fraction_pair(effective_coeff)),
                    ("labels", updated.attrs["labels"]),
                    ("output", updated.attrs["output"]),
                )
                spec = _infer("einsum", updated.inputs, dict(attrs), updated.spec)
                updated = Node("einsum", updated.inputs, spec, attrs)
                changed = True

        replacements[node] = updated
        if updated not in hashes:
            hashes[updated] = hash_node(updated, hashes)

    if not changed:
        return program
    outputs = {name: replacements[n] for name, n in program.outputs.items()}
    definitions = tuple(replacements[n] for n in program.definitions)
    return Program(
        outputs,
        definitions,
        remap_precision_execution(program, replacements, outputs, definitions),
    )


def _canonicalize_view(node: Node) -> Node:
    """Collapse representation-only chains without changing arithmetic order."""
    if node.op == "concat":
        axis = node.attrs["axis"]
        if any(
            child.op == "concat" and child.attrs["axis"] == axis
            for child in node.inputs
        ):
            flattened: list[Node] = []
            for child in node.inputs:
                if child.op == "concat" and child.attrs["axis"] == axis:
                    flattened.extend(child.inputs)
                else:
                    flattened.append(child)
            from .ir import MAX_CONCAT_INPUTS

            if len(flattened) <= MAX_CONCAT_INPUTS:
                return Node("concat", tuple(flattened), node.spec, (("axis", axis),))
    if len(node.inputs) != 1:
        return node
    value = node.inputs[0]
    if node.op == "cast" and node.attrs["dtype"] == value.spec.dtype:
        return value
    if node.op == "reshape":
        source = value.inputs[0] if value.op == "reshape" else value
        if node.spec.indices == source.spec.indices:
            return source
        if source is not value:
            return Node("reshape", (source,), node.spec)
    if node.op == "transpose" and value.op == "transpose":
        inner = value.attrs["axes"]
        outer = node.attrs["axes"]
        axes = tuple(inner[index] for index in outer)
        source = value.inputs[0]
        if axes == tuple(range(len(axes))):
            return source
        return Node("transpose", (source,), node.spec, (("axes", axes),))
    if node.op == "slice":
        if value.op == "slice":
            inner = value.attrs["ranges"]
            outer = node.attrs["ranges"]
            ranges = tuple(
                (inner_start + outer_start, inner_start + outer_stop)
                for (inner_start, _), (outer_start, outer_stop) in zip(
                    inner, outer, strict=True
                )
            )
            return Node(
                "slice",
                (value.inputs[0],),
                node.spec,
                (("ranges", ranges),),
            )
        full = tuple((0, index.extent) for index in value.spec.indices)
        if node.attrs["ranges"] == full:
            return value
    if node.op == "gather":
        axis = node.attrs["axis"]
        positions = node.attrs["positions"]
        if value.op == "gather" and value.attrs["axis"] == axis:
            inner = value.attrs["positions"]
            positions = tuple(inner[index] for index in positions)
            return _canonicalize_view(
                Node(
                    "gather",
                    (value.inputs[0],),
                    node.spec,
                    (("axis", axis), ("positions", positions)),
                )
            )
        if positions == tuple(range(value.spec.indices[axis].extent)):
            if node.spec == value.spec:
                return value
            return Node("reshape", (value,), node.spec)
    if node.op == "broadcast":
        axes = node.attrs["axes"]
        if (
            axes == tuple(range(len(value.spec.indices)))
            and node.spec.indices == value.spec.indices
        ):
            return value
    return node


def _tensor_effect(node: Node) -> EffectKind:
    """Map validated TensorIR primitives onto the shared effect contract."""
    return (
        EffectKind.PURE
        if node.op in PRIMITIVES or node.op in {"input", "constant"}
        else EffectKind.OPAQUE
    )


def _same_semantic_value(left: Node, right: Node) -> bool:
    """Guard a value-number bucket hit with complete TensorIR semantics."""
    return (
        left.op == right.op
        and spec_to_payload(left.spec, logical=True)
        == spec_to_payload(right.spec, logical=True)
        and left.attributes == right.attributes
        and len(left.inputs) == len(right.inputs)
        and all(a is b for a, b in zip(left.inputs, right.inputs, strict=True))
    )


def _propagate_identity(node: Node) -> Node:
    """Return a proven value-preserving source, without IEEE reassociation."""
    if node.op == "transpose" and node.attrs["axes"] == tuple(
        range(len(node.spec.indices))
    ):
        return node.inputs[0]
    return _canonicalize_algebra(_canonicalize_view(node))


def _value_number(program: Program) -> tuple[Program, ValueNumberingDiagnostics]:
    """Run copy propagation plus effect-aware GVN over one TensorIR program."""
    table = ValueNumberTable[Node](equivalent=_same_semantic_value)
    replacements: dict[Node, Node] = {}
    hashes: dict[Node, str] = {}
    numbers: dict[Node, int] = {}
    execution_contracts = precision_execution_contracts(program)

    for node in program.nodes:
        inputs = tuple(replacements[child] for child in node.inputs)
        updated = node
        if inputs != node.inputs:
            spec = _infer(node.op, inputs, node.attrs, node.spec)
            updated = Node(node.op, inputs, spec, node.attributes)

        updated = _propagate_identity(updated)
        source_number = numbers.get(updated)
        if source_number is not None:
            decision = table.copy(source_number, updated)
        else:
            digest = hash_node(updated, hashes)
            decision = table.number(
                (digest, execution_contracts.get(node)),
                updated,
                effect=_tensor_effect(updated),
            )
            if not decision.reused:
                hashes[decision.representative] = digest
                numbers[decision.representative] = decision.number

        replacements[node] = decision.representative
        numbers.setdefault(decision.representative, decision.number)

    outputs = {name: replacements[node] for name, node in program.outputs.items()}
    definitions = tuple(replacements[node] for node in program.definitions)
    return (
        Program(
            outputs,
            definitions,
            remap_precision_execution(program, replacements, outputs, definitions),
        ),
        table.diagnostics,
    )


def rewrite(program: Program, pass_name: str) -> Program:
    """Apply one named pass, preserving the pre-rewrite program for comparison."""
    if pass_name not in PASSES:
        raise ValueError(f"unsupported tensor rewrite: {pass_name}")
    if pass_name == "dead_nodes":
        live = set(program.live_nodes)
        definitions = tuple(node for node in program.definitions if node in live)
        replacements = {node: node for node in program.nodes}
        outputs = dict(program.outputs)
        provenance = remap_precision_execution(
            program, replacements, outputs, definitions
        )
        return Program(outputs, definitions, provenance)
    if pass_name == "contraction_canonicalization":
        return _canonicalize_contractions(program)
    if pass_name == "exact_cse":
        return _value_number(program)[0]
    replacements = {}
    for node in program.nodes:
        inputs = tuple(replacements[n] for n in node.inputs)
        updated = node
        if inputs != node.inputs:
            spec = _infer(node.op, inputs, node.attrs, node.spec)
            updated = Node(node.op, inputs, spec, node.attributes)
        if pass_name == "identity_transposes" and updated.op == "transpose":
            if updated.attrs["axes"] == tuple(range(len(updated.spec.indices))):
                updated = inputs[0]
        elif pass_name == "view_canonicalization":
            updated = _canonicalize_view(updated)
        elif pass_name == "algebraic_canonicalization":
            updated = _canonicalize_algebra(updated)
        elif pass_name == "scalar_constants":
            updated = _fold(updated)
        replacements[node] = updated
    outputs = {name: replacements[n] for name, n in program.outputs.items()}
    definitions = tuple(replacements[n] for n in program.definitions)
    return Program(
        outputs,
        definitions,
        remap_precision_execution(program, replacements, outputs, definitions),
    )


def _program_fingerprint(program: Program) -> str:
    """Track complete deterministic structure, including retained definitions."""
    return hashlib.sha256(program.dumps().encode()).hexdigest()


def _pass(
    pass_name: str,
    diagnostics: list[ValueNumberingDiagnostics] | None = None,
) -> typing.Callable[[Program], Program]:
    def apply(program: Program) -> Program:
        if pass_name == "exact_cse":
            result, stats = _value_number(program)
            if diagnostics is not None:
                diagnostics.append(stats)
            return result
        return rewrite(program, pass_name)

    return apply


def _project_requested_outputs(
    program: Program,
    requested_outputs: typing.Any,
) -> Program:
    """Make explicit output demand a compiler fact before liveness/scheduling."""

    if requested_outputs is None:
        return program
    if not isinstance(requested_outputs, (tuple, list)):
        raise TypeError("requested outputs must be a sequence")
    requested = tuple(requested_outputs)
    if not requested:
        raise ValueError("TensorIR specialization requires at least one output")
    if any(not isinstance(name, str) for name in requested):
        raise TypeError("requested output names must be strings")
    if len(set(requested)) != len(requested):
        raise ValueError("TensorIR specialization contains duplicate outputs")
    missing = tuple(name for name in requested if name not in program.outputs)
    if missing:
        names = ", ".join(sorted(missing))
        raise ValueError(f"TensorIR specialization requests unknown outputs: {names}")
    if set(requested) == set(program.outputs):
        return program
    outputs = {name: program.outputs[name] for name in requested}
    candidate = Program(outputs, definitions=program.definitions)
    provenance = remap_precision_execution(
        program,
        {node: node for node in candidate.live_nodes},
        outputs,
        program.definitions,
        allow_pruned=True,
    )
    return Program(outputs, definitions=program.definitions, provenance=provenance)


def _input_names(program: Program) -> tuple[str, ...]:
    return tuple(
        sorted(node.attrs["name"] for node in program.nodes if node.op == "input")
    )


def _pruning_diagnostics(
    before: Program,
    requested: Program,
    after: Program,
    *,
    require_minimal: bool = True,
) -> dict[str, typing.Any]:
    """Summarize #673 output/input/DCE pruning before backend lowering."""

    before_nodes = before.nodes
    after_nodes = after.nodes
    after_live_nodes = after.live_nodes
    available_outputs = tuple(before.outputs)
    requested_outputs = tuple(requested.outputs)
    retained_outputs = tuple(after.outputs)
    if requested_outputs != retained_outputs:
        raise ValueError("TensorIR optimizer changed requested output names")
    minimal_before_lowering = after_nodes == after_live_nodes
    if require_minimal and not minimal_before_lowering:
        raise ValueError("TensorIR optimizer left dead definitions before lowering")
    before_inputs = _input_names(before)
    after_inputs = _input_names(after)
    if not set(after_inputs) <= set(before_inputs):
        raise ValueError("TensorIR optimizer introduced a new external input")
    removed_outputs = tuple(
        name for name in available_outputs if name not in set(requested_outputs)
    )
    removed_inputs = tuple(
        name for name in before_inputs if name not in set(after_inputs)
    )
    return {
        "schema": "generativeqc.compiler.pruning.v1",
        "nodes_before": len(before_nodes),
        "nodes_after": len(after_nodes),
        "nodes_removed": len(before_nodes) - len(after_nodes),
        "definitions_before": len(before.definitions),
        "definitions_after": len(after.definitions),
        "definitions_removed": len(before.definitions) - len(after.definitions),
        "available_outputs": list(available_outputs),
        "requested_outputs": list(requested_outputs),
        "retained_outputs": list(retained_outputs),
        "removed_outputs": list(removed_outputs),
        "inputs_before": list(before_inputs),
        "inputs_after": list(after_inputs),
        "removed_inputs": list(removed_inputs),
        "minimal_before_lowering": minimal_before_lowering,
    }


def _optimizer(
    diagnostics: list[ValueNumberingDiagnostics] | None = None,
    *,
    allow_algebraic_contraction_rewrites: bool = False,
) -> PassManager[Program]:
    return PassManager(
        name="tensor.optimize",
        version=5,
        stages=(
            PassStage("dead_nodes", 1, _pass("dead_nodes"), invalidates=("liveness",)),
            PassStage("identity_transposes", 1, _pass("identity_transposes")),
            PassStage(
                "view_canonicalization",
                2,
                _pass("view_canonicalization"),
                invalidates=("liveness",),
            ),
            PassStage(
                "algebraic_canonicalization",
                2,
                _pass("algebraic_canonicalization"),
                invalidates=("liveness",),
            ),
            PassStage(
                "contraction_canonicalization",
                2 if allow_algebraic_contraction_rewrites else 1,
                lambda program: _canonicalize_contractions(
                    program,
                    allow_algebraic_rewrites=allow_algebraic_contraction_rewrites,
                ),
                invalidates=("liveness",),
            ),
            PassStage(
                "exact_cse",
                2,
                _pass("exact_cse", diagnostics),
                invalidates=("liveness",),
            ),
            PassStage(
                "scalar_constants",
                2,
                _pass("scalar_constants"),
                invalidates=("liveness",),
            ),
            # Folding may expose new value-number and liveness opportunities.
            PassStage(
                "post_fold_exact_cse",
                2,
                _pass("exact_cse", diagnostics),
                invalidates=("liveness",),
            ),
            PassStage(
                "post_fold_dead_nodes",
                1,
                _pass("dead_nodes"),
                invalidates=("liveness",),
            ),
        ),
        fingerprint=_program_fingerprint,
    )


def optimize(
    program: Program,
    *,
    requested_outputs: typing.Any = None,
    reassociate_contractions: bool = False,
    allow_algebraic_contraction_rewrites: bool | None = None,
    disabled_passes: typing.Any = (),
    stop_after: str | None = None,
) -> Program:
    """Run the TensorIR pipeline with explicit diagnostic bisection controls.

    disabled_passes and stop_after expose the shared PassManager controls without
    changing the default production pipeline. Non-default controls are recorded
    in provenance and participate in optimizer identity so diagnostic artifacts
    cannot be mistaken for the canonical optimized program.
    """
    if type(reassociate_contractions) is not bool:
        raise TypeError("reassociate_contractions must be a Boolean")
    if (
        allow_algebraic_contraction_rewrites is not None
        and type(allow_algebraic_contraction_rewrites) is not bool
    ):
        raise TypeError(
            "allow_algebraic_contraction_rewrites must be a Boolean or None"
        )
    allow_algebraic = (
        reassociate_contractions
        if allow_algebraic_contraction_rewrites is None
        else allow_algebraic_contraction_rewrites
    )
    requested = _project_requested_outputs(program, requested_outputs)
    value_numbering_diagnostics: list[ValueNumberingDiagnostics] = []
    run = _optimizer(
        value_numbering_diagnostics,
        allow_algebraic_contraction_rewrites=allow_algebraic,
    ).run(
        requested,
        disabled=disabled_passes,
        stop_after=stop_after,
    )
    diagnostic_bisection = bool(run.disabled or run.stopped_after is not None)
    baseline = run.value
    pruning = _pruning_diagnostics(
        program,
        requested,
        baseline,
        require_minimal=not diagnostic_bisection,
    )
    reassociated = (
        reassociate_einsums(baseline) if reassociate_contractions else baseline
    )
    result = reassociated
    # Contraction reassociation creates binary sub-contractions that frequently
    # recur across multi-root graphs (e.g., CC residuals and Lambda VJPs). Run
    # algebraic contraction canonicalization + exact value numbering + dead-node
    # pruning on the reassociated graph so duplicate binary intermediates share.
    if (
        reassociate_contractions
        and not diagnostic_bisection
        and reassociated.logical_hash != baseline.logical_hash
    ):
        if "contraction_canonicalization" not in run.disabled:
            result = _canonicalize_contractions(
                reassociated, allow_algebraic_rewrites=allow_algebraic
            )
        result, post_reassociation_stats = _value_number(result)
        value_numbering_diagnostics.append(post_reassociation_stats)
        result = rewrite(result, "dead_nodes")
    complexity_diagnostics = None
    if reassociate_contractions:
        complexity_diagnostics = {
            "requested": analyze_complexity(requested).summary_payload(),
            "reassociated": analyze_complexity(reassociated).summary_payload(),
            "optimized": analyze_complexity(result).summary_payload(),
            "reassociation": {
                "enabled": True,
                "changed": baseline.logical_hash != reassociated.logical_hash,
                "logical_hash": reassociated.logical_hash,
                "post_cse_changed": (
                    len(result.live_nodes) != len(reassociated.live_nodes)
                    or result.logical_hash != reassociated.logical_hash
                ),
            },
        }
    return Program(
        result.outputs,
        provenance={
            **result.provenance,
            "original_logical_hash": program.logical_hash,
            "specialized_logical_hash": requested.logical_hash,
            "pruning_diagnostics": pruning,
            **(
                {"complexity_diagnostics": complexity_diagnostics}
                if complexity_diagnostics is not None
                else {}
            ),
            # Keep the established rewrite inventory for compatibility.
            "rewrites": list(PASSES) + ["exact_cse", "dead_nodes"],
            "optimizer_identity": run.pipeline_identity,
            "optimizer_diagnostics": {
                "nodes_before": len(program.nodes),
                "nodes_after": len(result.nodes),
                "disabled_passes": list(run.disabled),
                "stopped_after": run.stopped_after,
                "value_numbering": [
                    stats.to_payload() for stats in value_numbering_diagnostics
                ],
            },
            "optimizer_passes": [
                {
                    "name": record.name,
                    "version": record.version,
                    "changed": record.changed,
                    "before": record.before,
                    "after": record.after,
                    "invalidated_analyses": list(record.invalidated_analyses),
                }
                for record in run.records
            ],
        },
        definitions=result.definitions if diagnostic_bisection else (),
    )


PRODUCTION_BACKENDS = frozenset(("cpu", "cuda", "portable", "scalar"))


def prepare_for_backend(
    program: Program,
    backend: str,
    *,
    requested_outputs: typing.Any = None,
    preserve_reduction_order: bool = False,
    disabled_passes: typing.Any = (),
    stop_after: str | None = None,
    allow_cpu_boolean: bool = False,
    allow_cpu_where: bool = False,
    allow_cuda_boolean: bool = False,
    allow_cuda_where: bool = False,
) -> Program:
    """Prepare one production TensorIR program before backend-specific lowering.

    Portable preparation denotes one generated scientific source compiled for both
    CPU and CUDA; it is a provenance/lowering domain, not a third execution backend.
    The shared exact optimizer pipeline runs unless diagnostic controls select a
    prefix or disable passes. Default preparation inherits such controls from an
    already diagnostic input, so subsequent lowering does not erase the selection.
    Explicit non-default controls replace that selection; optimize(program)
    without controls resets it to the canonical pipeline.
    CPU/CUDA/portable lowering additionally applies
    only compiler-proven strict symbolic-degree contraction reassociation unless
    the caller explicitly preserves the source reduction tree. Explicit
    precision-execution programs keep their original tree until precision for
    compiler-created intermediates is defined.
    Boolean admission is opt-in for the materializing CPU owner. Shared CPU
    preparation and other emitters retain their fail-closed default.
    Forward where admission is a separate opt-in requiring that Boolean owner;
    dtype and primitive qualification remain the emitter's responsibility.
    """

    if not isinstance(program, Program):
        raise TypeError("production preparation requires a TensorIR Program")
    if backend not in PRODUCTION_BACKENDS:
        raise ValueError(f"unsupported TensorIR production backend: {backend}")
    if type(allow_cpu_boolean) is not bool or (allow_cpu_boolean and backend != "cpu"):
        raise ValueError("Boolean admission is limited to the materializing CPU owner")
    if type(allow_cpu_where) is not bool or (
        allow_cpu_where and (backend != "cpu" or not allow_cpu_boolean)
    ):
        raise ValueError("where admission requires the materializing CPU Boolean owner")
    if type(allow_cuda_boolean) is not bool or (
        allow_cuda_boolean and backend != "cuda"
    ):
        raise ValueError("CUDA Boolean admission is limited to the CUDA backend")
    if type(allow_cuda_where) is not bool or (
        allow_cuda_where and (backend != "cuda" or not allow_cuda_boolean)
    ):
        raise ValueError("CUDA where admission requires the CUDA Boolean owner")
    allow_boolean = allow_cpu_boolean or allow_cuda_boolean
    allow_where = allow_cpu_where or allow_cuda_where
    if type(preserve_reduction_order) is not bool:
        raise TypeError("preserve_reduction_order must be a Boolean")
    # Production emitters/planners prepare their input again. Carry an explicit
    # diagnostic selection across that boundary instead of silently running the
    # full pipeline and erasing the very regression being bisected. Calling
    # optimize(program) explicitly resets the selection to the canonical pipeline.
    if not disabled_passes and stop_after is None:
        inherited = program.provenance.get("optimizer_diagnostics", {})
        disabled_passes = inherited.get("disabled_passes", ())
        stop_after = inherited.get("stopped_after")
    allow_reassociation = (
        backend in ("cpu", "cuda", "portable")
        and not preserve_reduction_order
        and program.provenance.get("precision_execution") is None
    )
    prepared = optimize(
        program,
        requested_outputs=requested_outputs,
        reassociate_contractions=allow_reassociation,
        disabled_passes=disabled_passes,
        stop_after=stop_after,
    )
    if not allow_where and any(node.op == "where" for node in prepared.live_nodes):
        raise ValueError(f"{backend} TensorIR lowering does not support where")
    if backend not in ("cpu", "cuda") and any(
        node.op == "concat" for node in prepared.live_nodes
    ):
        raise ValueError(f"{backend} TensorIR lowering does not support concat")
    if not allow_boolean and any(
        node.spec.dtype == "bool"
        or node.op
        in {"equal", "not_equal", "greater", "greater_equal", "less", "less_equal"}
        for node in prepared.live_nodes
    ):
        raise ValueError(
            f"{backend} TensorIR lowering does not support bool data or comparisons"
        )
    diagnostics = prepared.provenance["optimizer_diagnostics"]
    diagnostic_bisection = bool(
        diagnostics["disabled_passes"] or diagnostics["stopped_after"] is not None
    )
    unchanged = (
        requested_outputs is None
        and not diagnostic_bisection
        and tuple(prepared.outputs) == tuple(program.outputs)
        and prepared.logical_hash == program.logical_hash
        and len(prepared.nodes) == len(program.nodes)
    )
    if unchanged:
        return program
    return Program(
        prepared.outputs,
        provenance={
            **prepared.provenance,
            "production_preparation": {
                "schema": "generativeqc.tensor.production-preparation.v1",
                "backend": backend,
                "preserve_reduction_order": preserve_reduction_order,
                "reassociation_enabled": allow_reassociation,
                "disabled_passes": list(
                    prepared.provenance["optimizer_diagnostics"]["disabled_passes"]
                ),
                "stopped_after": prepared.provenance["optimizer_diagnostics"][
                    "stopped_after"
                ],
            },
        },
        definitions=prepared.definitions if diagnostic_bisection else (),
    )
