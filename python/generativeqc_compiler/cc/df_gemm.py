"""Pack DF binary contractions without changing the audited contraction tree.

The bounded residual already forbids three/four-virtual intermediates. Packing
only permutes existing operand/result axes, so that storage invariant survives.
All extra arrays are ordinary IR nodes charged by the native arena planner.
"""

from __future__ import annotations

from fractions import Fraction
from string import ascii_letters

from generative_compiler.tensor import Node, Program, einsum, optimize
from generative_compiler.tensor.cuda_gemm import GemmContract, gemm_contract
from generative_compiler.tensor.ir import infer_node_spec, transpose


def _unwrap_transpose(
    value: Node, labels: tuple[int, ...]
) -> tuple[Node, tuple[int, ...]]:
    """Compose any chained transpose views directly into the operand's label order."""
    while value.op == "transpose":
        axes = value.attrs["axes"]
        labels = tuple(labels[axes.index(axis)] for axis in range(len(axes)))
        value = value.inputs[0]
    return value, labels


def _matrix_operand(
    value: Node,
    labels: tuple[int, ...],
    batch: tuple[int, ...],
    rows: tuple[int, ...],
    columns: tuple[int, ...],
) -> tuple[Node, tuple[int, ...]]:
    """Fold permutation views into labels before deciding whether to pack.

    Native GEMM accepts either row/column group order via its transpose flag.
    Only whole matrix groups may swap; the order within a flattened group and
    the leading batch axes must remain exact, even when extents happen to match.
    """
    value, labels = _unwrap_transpose(value, labels)
    order = batch + rows + columns
    if labels in (order, batch + columns + rows):
        return value, labels
    axes = tuple(labels.index(label) for label in order)
    return transpose(value, axes), order


def pack_df_contractions(program: Program, *, allow_batch: bool = False) -> Program:
    """Expose matrix products with transpose-aware, explicitly budgeted layouts.

    Repeated indices, one-sided reductions, multi-operand contractions and
    elementwise products retain their original scalar lowering. Never infer
    spin/orbital symmetry or remove a contraction label from shape equality.
    """

    # Pre-scan binary GEMM contractions keyed by
    # (a_base, b_base, batch_pairs, k_pairs) with canonical base-operand output
    # coordinates so we never break CSE deduplication between two contractions
    # that compute the exact same tensor product in different output
    # orientations (where sharing one O(N^3) GEMM + a cheap transpose beats
    # running two GEMMs), while avoiding false collisions between batch vs k
    # axes or alpha-renumbered labels for the same output orientation.
    def _contraction_key_and_orientation(
        lhs: Node,
        rhs: Node,
        contract: GemmContract,
    ) -> tuple[
        tuple[
            Node,
            Node,
            tuple[tuple[int, int], ...],
            tuple[tuple[int, int], ...],
        ],
        tuple[tuple[int, int], ...],
    ]:
        a_base, a_raw = _unwrap_transpose(lhs, contract.a_labels)
        b_base, b_raw = _unwrap_transpose(rhs, contract.b_labels)
        batch_set = set(contract.batch_labels)
        k_set = set(contract.k_labels)
        a_pos = {lbl: idx for idx, lbl in enumerate(a_raw)}
        b_pos = {lbl: idx for idx, lbl in enumerate(b_raw)}
        batch_pairs = tuple(
            (a_pos[lbl], b_pos[lbl]) for lbl in a_raw if lbl in batch_set
        )
        k_pairs = tuple((a_pos[lbl], b_pos[lbl]) for lbl in a_raw if lbl in k_set)
        out_coords = tuple(
            (0, a_pos[lbl]) if lbl in a_pos else (1, b_pos[lbl])
            for lbl in contract.output_labels
        )
        return (a_base, b_base, batch_pairs, k_pairs), out_coords

    pair_orientations: dict[
        tuple[
            Node,
            Node,
            tuple[tuple[int, int], ...],
            tuple[tuple[int, int], ...],
        ],
        set[tuple[tuple[int, int], ...]],
    ] = {}
    for node in program.dependency_order:
        contract = gemm_contract(node)
        if (
            contract is None
            or (contract.batch_labels and not allow_batch)
            or not contract.m_labels
            or not contract.n_labels
            or not contract.k_labels
        ):
            continue
        key, out_coords = _contraction_key_and_orientation(
            node.inputs[0], node.inputs[1], contract
        )
        pair_orientations.setdefault(key, set()).add(out_coords)

    mapped: dict[Node, Node] = {}
    for node in program.dependency_order:
        inputs = tuple(mapped[x] for x in node.inputs)
        # Packing preserves domains but alpha-renames contraction indices. Infer
        # dependent metadata just as the shared IR rewrite passes do.
        current = (
            node
            if inputs == node.inputs
            else Node(
                node.op,
                inputs,
                infer_node_spec(node.op, inputs, node.attrs, node.spec),
                node.attributes,
            )
        )
        contract = gemm_contract(current)
        if (
            contract is None
            or (contract.batch_labels and not allow_batch)
            or not contract.m_labels
            or not contract.n_labels
            or not contract.k_labels
        ):
            mapped[node] = current
            continue

        def packed(
            value: Node, original: tuple[int, ...], order: tuple[int, ...]
        ) -> Node:
            axes = tuple(original.index(label) for label in order)
            return value if axes == tuple(range(len(axes))) else transpose(value, axes)

        batch_labels = contract.batch_labels
        m_labels = contract.m_labels
        n_labels = contract.n_labels
        k_labels = contract.k_labels
        out_labels = contract.output_labels
        direct_out = out_labels == contract.c_order
        swapped_out = out_labels == batch_labels + n_labels + m_labels

        orig_key, _ = _contraction_key_and_orientation(
            node.inputs[0], node.inputs[1], contract
        )
        shared_pair = len(pair_orientations.get(orig_key, ())) > 1
        if shared_pair:
            swapped_out = False

        if not direct_out and not swapped_out and not shared_pair:
            # Output requires a transpose regardless, so adopt an operand's
            # internal M/N axis order whenever doing so eliminates an input
            # transpose on that operand without changing the single output pack.
            _, a_raw = _unwrap_transpose(current.inputs[0], contract.a_labels)
            _, b_raw = _unwrap_transpose(current.inputs[1], contract.b_labels)
            m_set = set(m_labels)
            m_cand = tuple(label for label in a_raw if label in m_set)
            if a_raw in (
                batch_labels + m_cand + k_labels,
                batch_labels + k_labels + m_cand,
            ):
                m_labels = m_cand
            n_set = set(n_labels)
            n_cand = tuple(label for label in b_raw if label in n_set)
            if b_raw in (
                batch_labels + k_labels + n_cand,
                batch_labels + n_cand + k_labels,
            ):
                n_labels = n_cand

        # Lambda AD introduces permutation nodes whose labels can be composed
        # into the GEMM binding instead of materializing another seed buffer.
        a, a_labels = _matrix_operand(
            current.inputs[0],
            contract.a_labels,
            batch_labels,
            m_labels,
            k_labels,
        )
        b, b_labels = _matrix_operand(
            current.inputs[1],
            contract.b_labels,
            batch_labels,
            k_labels,
            n_labels,
        )

        def word(labels: tuple[int, ...]) -> str:
            return "".join(ascii_letters[label] for label in labels)

        coeff = Fraction(*current.attrs["coefficient"])
        if swapped_out:
            # Emit B @ A -> batch + N + M directly as a plain direct GEMM with
            # identical k-reduction order and zero output transpose/buffer.
            mapped[node] = einsum(
                word(b_labels) + "," + word(a_labels) + "->" + word(out_labels),
                b,
                a,
                coefficient=coeff,
            )
        else:
            c_order = batch_labels + m_labels + n_labels
            result = einsum(
                word(a_labels) + "," + word(b_labels) + "->" + word(c_order),
                a,
                b,
                coefficient=coeff,
            )
            mapped[node] = packed(result, c_order, out_labels)
    result = optimize(
        Program({name: mapped[value] for name, value in program.outputs.items()})
    )
    if any(
        sum(i.space.kind == "virtual" for i in n.spec.indices) > 2
        for n in result.live_nodes
    ):
        raise ValueError("DF GEMM packing reconstructed an omitted virtual block")
    return Program(
        result.outputs,
        provenance={
            **program.provenance,
            "native_execution_order": "dependencies",
            "df_binary_layout": "packed matrix axes with transpose-aware operands",
        },
    )
