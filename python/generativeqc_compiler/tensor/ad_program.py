"""Demand-driven TensorIR derivative programs for #151 slice B.

The forward and reverse rules in :mod:`generativeqc_compiler.tensor.autodiff` are
reference interpreters.  This module turns the same rules into immutable,
backend-independent :class:`~generativeqc_compiler.tensor.program.Program` DAGs that
can be executed by the CPU interpreter or lowered by the existing
``cuda_plan``/``cuda_execute`` path.

Generation is demand driven: only requested output tangents/cotangents and
only primal nodes on a requested dependency path produce new nodes.  A
requested output with no active tangent becomes an explicit zero-like node,
so provenance never depends on Python control-flow state.

Slice B generates forward and reverse programs for every differentiable
primitive. Non-differentiable comparisons are rebuilt when preserving primal
definitions but reject if selected for AD. Gather/slice use exact incidence
matrices and repeated einsum labels use exact identity projections. Packed
parameters are expanded through an explicit unpack DAG, and their reverse
programs apply the weighted transpose; callers request this with the
``packed=`` mapping. Dense symmetry-constrained inputs
keep their dense storage: forward seeds obey the declared symmetry and reverse
results use a signed-permutation group projector under the dense inner product,
without constructing coordinate-incidence matrices.
"""

from __future__ import annotations

import hashlib
import json
import typing
from dataclasses import dataclass, replace
from fractions import Fraction
from itertools import pairwise
from types import MappingProxyType

from .ir import (
    COMPARISONS,
    LOGICAL_OPS,
    TRANSCENDENTALS,
    Node,
    _execution_power_exponent,
    add,
    atan2,
    broadcast,
    cast,
    compare,
    concat,
    concat_ranges,
    constant,
    cos,
    cubic_spline_1d,
    divide,
    einsum,
    exp,
    gather,
    grouped_einsum,
    indexed_gather,
    input_tensor,
    log,
    logical_and,
    logical_not,
    logical_or,
    multiply,
    power,
    reduce_sum,
    reshape,
    runtime_cartesian_scatter_add,
    runtime_cartesian_select,
    runtime_indexed_max,
    runtime_indexed_scatter_add,
    runtime_indexed_select,
    runtime_segment_broadcast,
    runtime_segment_sum,
    scaled_bilinear,
    scatter_add,
    segment_sum,
    sin,
    slice_tensor,
    sqrt,
    stop_gradient,
    tanh,
    transpose,
    where,
)
from .precision import derivative_precision_provenance
from .program import Program
from .types import Index, IndexSpace, TensorSpec

if typing.TYPE_CHECKING:
    from collections.abc import Mapping

    from .packing import PackedLayout

GENERATION_SCHEMA = "generativeqc.tensor.ad_program"
GENERATION_VERSION = 3
TANGENT_PREFIX = "d_"
COTANGENT_PREFIX = "bar_"
DEFAULT_MAX_ELEMENTS = 1_000_000
ALPHABET = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"


def _input_groups(program: Program) -> dict[str, tuple[Node, ...]]:
    """Group declared input occurrences, including disconnected AD arguments."""
    groups: dict[str, list[Node]] = {}
    for node in program.nodes:
        if node.op == "input":
            groups.setdefault(node.attrs["name"], []).append(node)
    return {name: tuple(nodes) for name, nodes in groups.items()}


def _input_nodes(program: Program) -> dict[str, Node]:
    return {name: nodes[0] for name, nodes in _input_groups(program).items()}


def _inverse_permutation(order: typing.Iterable[int]) -> tuple[int, ...]:
    order = tuple(order)
    inverse = [0] * len(order)
    for position, axis in enumerate(order):
        inverse[axis] = position
    return tuple(inverse)


def _select_names(mapping: Mapping, names: typing.Any, label: str) -> dict:
    if names is None:
        return dict(mapping)
    if isinstance(names, str):
        raise TypeError(f"{label} names must be an iterable, not a string")
    selected = {}
    for name in names:
        if not isinstance(name, str) or name not in mapping:
            raise ValueError(f"unknown {label} name: {name!r}")
        if name in selected:
            raise ValueError(f"duplicate {label} name: {name}")
        selected[name] = mapping[name]
    if not selected:
        raise ValueError(f"at least one {label} name is required")
    return selected


def _coefficient(pair: typing.Any) -> Fraction:
    return Fraction(*pair)


def _scale(node: Node, pair: typing.Any) -> Node:
    """Exact scalar multiple through a one-operand add node, eliding exact 1."""
    coeff = _coefficient(pair)
    if coeff == 1:
        return node
    return add(node, coefficients=(coeff,))


def _combine(terms: typing.Any, *, unwrapped: set[Node] | None = None) -> Node | None:
    """Exact ordered sum of non-None terms; None means identically zero.

    Folds single-operand scaled ``add`` terms directly into the multi-operand
    linear combination while preserving exact left-to-right summation order.
    When ``unwrapped`` is provided, folded single-operand ``add`` nodes are
    recorded so callers can prune them from non-live definition tables.
    """
    filtered = [term for term in terms if term is not None]
    if not filtered:
        return None
    if len(filtered) == 1:
        return filtered[0]
    operands: list[Node] = []
    coefficients: list[Fraction] = []
    for term in filtered:
        if term.op == "add" and len(term.inputs) == 1:
            if unwrapped is not None:
                unwrapped.add(term)
            operands.append(term.inputs[0])
            coefficients.append(_coefficient(term.attrs["coefficients"][0]))
        else:
            operands.append(term)
            coefficients.append(Fraction(1))
    return add(*operands, coefficients=tuple(coefficients))


def _zero_like(node: Node) -> Node:
    """A zero tensor with the same logical type, retaining its primal node."""
    return add(node, node, coefficients=(0, 0))


def _scaled_partial(node: Node, weight: Node, index: int) -> Node:
    """A weighted partial of the fused primitive, reused by both AD modes."""
    a, b, c, d, e, f = node.inputs
    zero = _zero_like(weight)
    other = (b, a, d, c, node, node)[index]
    if index < 4:
        den1, den2 = e, f
    else:
        scalar = constant(
            1,
            TensorSpec(
                dtype=node.spec.dtype,
                representation=node.spec.representation,
                role="constant",
            ),
        )
        den1, den2 = node.inputs[index], broadcast(scalar, node.spec.indices, ())
    terms = (weight, other, zero, zero) if index < 2 else (zero, zero, weight, other)
    return scaled_bilinear(*terms, den1, den2)


def _equation(labels: typing.Any, output: typing.Any) -> str:
    """Reconstruct an alphabetic equation from canonical integer labels."""
    unique = []
    for operand_labels in labels:
        for label in operand_labels:
            if label not in unique:
                unique.append(label)
    for label in output:
        if label not in unique:
            unique.append(label)
    if len(unique) > len(ALPHABET):
        raise ValueError("einsum equation exceeds the single-character alphabet")
    mapping = {label: ALPHABET[index] for index, label in enumerate(unique)}
    left = ",".join(
        "".join(mapping[label] for label in operand_labels) for operand_labels in labels
    )
    right = "".join(mapping[label] for label in output)
    return f"{left}->{right}"


def _derivative_input(node: Node, name: str) -> Node:
    """Create a read-only tangent/cotangent input with the primal logical type."""
    spec = replace(node.spec, role="input", differentiable=False)
    return input_tensor(name, spec)


def _constant_ones_for_axes(
    operand: Node, axes: typing.Any, *, max_elements: int
) -> Node | None:
    """Create a minimal all-ones operand carrying only missing output labels."""
    axes = tuple(axes)
    if not axes:
        return None
    spec = TensorSpec(
        tuple(operand.spec.indices[axis] for axis in axes),
        dtype=operand.spec.dtype,
        representation=operand.spec.representation,
        role="constant",
    )
    if spec.size > max_elements:
        raise ValueError(
            "demand-driven VJP einsum needs an all-ones operand above the "
            "configured element budget; use the CPU interpreter reference"
        )
    return constant((1,) * spec.size, spec)


def _identity_constant(
    axis: Index, dtype: str, representation: str, *, max_elements: int
) -> Node:
    """Exact identity matrix on one repeated-label orbit."""
    size = axis.extent
    if size * size > max_elements:
        raise ValueError(
            "demand-driven VJP diagonal projection exceeds the configured "
            "element budget; use the CPU interpreter reference"
        )
    row = Index("identity_row", axis.space, axis.start, axis.stop, axis.selection)
    column = Index("identity_col", axis.space, axis.start, axis.stop, axis.selection)
    spec = TensorSpec(
        (row, column),
        dtype=dtype,
        representation=representation,
        role="constant",
    )
    values = tuple(1 if i == j else 0 for i in range(size) for j in range(size))
    return constant(values, spec, structure="identity")


def _transcendental_partial(node: Node, weight: Node) -> Node:
    """Generate weighted partials while retaining the original error boundary."""
    x = node.inputs[0]
    if node.op == "exp":
        return multiply(node, weight)
    if node.op == "sin":
        return multiply(cos(x), weight)
    if node.op == "cos":
        return add(multiply(sin(x), weight), coefficients=(-1,))
    if node.op == "tanh":
        scalar_one = constant(
            (1,),
            TensorSpec((), dtype=node.spec.dtype, role="constant"),
        )
        one = (
            scalar_one
            if not node.spec.indices
            else broadcast(scalar_one, node.spec.indices, ())
        )
        slope = add(one, multiply(node, node), coefficients=(1, -1))
        return multiply(slope, weight)
    if node.op == "sqrt":
        # Keeps sqrt's primal check and rejects the singular derivative at zero.
        return divide(weight, add(node, coefficients=(2,)))
    guard = _zero_like(node)
    if node.op == "log":
        return add(guard, divide(weight, x))
    p = _execution_power_exponent(node.attrs["exponent"], node.spec.dtype)
    if p == 0:
        return add(guard, _zero_like(weight))
    if p == 1:
        return add(guard, weight)
    # Retain the primal check even when its result is not needed by the slope.
    # x**(p-1), rather than x**p/x, preserves slopes after primal underflow.
    partial = add(multiply(weight, power(x, p - 1)), coefficients=(p,))
    return add(guard, partial)


def _grouped_einsum_equation(
    labels: tuple[tuple[int, ...], tuple[int, ...]],
    output: tuple[int, ...],
) -> str:
    """Reconstruct a canonical alphabetic equation string from grouped_einsum attrs."""
    all_labels = sorted({lbl for row in labels for lbl in row} | set(output))
    if len(all_labels) > len(ALPHABET):
        raise ValueError("grouped_einsum exceeds available alphabetic label budget")
    chars = {lbl: ALPHABET[i] for i, lbl in enumerate(all_labels)}
    lhs_str = "".join(chars[lbl] for lbl in labels[0])
    rhs_str = "".join(chars[lbl] for lbl in labels[1])
    out_str = "".join(chars[lbl] for lbl in output)
    return f"{lhs_str},{rhs_str}->{out_str}"


def _jvp_graph(node: Node, operand_tangents: typing.Any) -> Node | None:
    """Generate one forward tangent expression, or None for exact zero."""
    if node.op == "add":
        active_pairs = [
            (tangent, _coefficient(coefficient))
            for tangent, coefficient in zip(
                operand_tangents,
                node.attrs["coefficients"],
                strict=True,
            )
            if tangent is not None
        ]
        if not active_pairs:
            return None
        if len(active_pairs) == 1:
            tangent, coeff = active_pairs[0]
            return tangent if coeff == 1 else add(tangent, coefficients=(coeff,))
        return add(
            *(tangent for tangent, _ in active_pairs),
            coefficients=tuple(coeff for _, coeff in active_pairs),
        )
    if node.op == "multiply":
        left, right = node.inputs
        return _combine(
            [
                None
                if operand_tangents[0] is None
                else multiply(operand_tangents[0], right),
                None
                if operand_tangents[1] is None
                else multiply(left, operand_tangents[1]),
            ]
        )
    if node.op == "divide":
        numerator, denominator = node.inputs
        dx, dy = operand_tangents
        if dy is None:
            return None if dx is None else divide(dx, denominator)
        zero = _zero_like(dy)
        return scaled_bilinear(
            zero if dx is None else dx,
            denominator,
            numerator,
            dy,
            denominator,
            denominator,
        )
    if node.op == "cubic_spline_1d":
        tx = operand_tangents[0]
        if tx is None:
            return None
        deriv = int(node.attrs["deriv"])
        if deriv >= 3:
            return _zero_like(node)
        slope = cubic_spline_1d(
            node.inputs[0],
            node.inputs[1],
            Fraction(*node.attrs["lower"]),
            Fraction(*node.attrs["inv_step"]),
            deriv=deriv + 1,
        )
        tx_bcast = broadcast(
            tx,
            node.spec.indices,
            tuple(range(len(node.inputs[0].spec.indices))),
        )
        return multiply(tx_bcast, slope)
    if node.op == "atan2":
        y, x = node.inputs
        dy, dx = operand_tangents
        if dy is None and dx is None:
            return None
        # Use theta = atan2(y, x) so r = x*cos(theta) + y*sin(theta) avoids
        # intermediate x^2 + y^2 overflow/underflow while still rejecting (0, 0).
        cos_t, sin_t = cos(node), sin(node)
        radius = add(multiply(x, cos_t), multiply(y, sin_t))
        one = broadcast(
            constant(
                1,
                TensorSpec(
                    dtype=node.spec.dtype,
                    representation=node.spec.representation,
                    role="constant",
                ),
            ),
            node.spec.indices,
            (),
        )
        zero = _zero_like(node)
        return scaled_bilinear(
            zero if dy is None else dy,
            cos_t,
            zero if dx is None else dx,
            sin_t,
            radius,
            one,
        )
    if node.op == "scaled_bilinear":
        return _combine(
            _scaled_partial(node, tangent, index)
            for index, tangent in enumerate(operand_tangents)
            if tangent is not None
        )
    if node.op == "einsum":
        equation = _equation(node.attrs["labels"], node.attrs["output"])
        terms = []
        for differentiated, tangent in enumerate(operand_tangents):
            if tangent is None:
                continue
            operands = [
                tangent if index == differentiated else operand
                for index, operand in enumerate(node.inputs)
            ]
            terms.append(
                einsum(
                    equation,
                    *operands,
                    coefficient=_coefficient(node.attrs["coefficient"]),
                )
            )
        return _combine(terms)
    if node.op == "concat":
        axis = node.attrs["axis"]
        return concat(
            tuple(
                tangent if tangent is not None else _zero_like(operand)
                for operand, tangent in zip(node.inputs, operand_tangents, strict=True)
            ),
            axis,
            node.spec.indices[axis],
        )
    if node.op == "grouped_einsum":
        lhs, rhs, offsets = node.inputs
        eq = _grouped_einsum_equation(node.attrs["labels"], node.attrs["output"])
        return _combine(
            [
                None
                if operand_tangents[0] is None
                else grouped_einsum(
                    eq,
                    operand_tangents[0],
                    rhs,
                    offsets,
                    node.spec.indices[0],
                    coefficient=Fraction(*node.attrs["coefficient"]),
                ),
                None
                if operand_tangents[1] is None
                else grouped_einsum(
                    eq,
                    lhs,
                    operand_tangents[1],
                    offsets,
                    node.spec.indices[0],
                    coefficient=Fraction(*node.attrs["coefficient"]),
                ),
            ]
        )
    tangent = operand_tangents[0]
    if tangent is None:
        return None
    if node.op == "cast":
        return cast(tangent, node.spec.dtype)
    if node.op in TRANSCENDENTALS:
        return _transcendental_partial(node, tangent)
    if node.op == "transpose":
        axes = node.attrs["axes"]
        if axes == tuple(range(len(axes))):
            return tangent
        return transpose(tangent, axes)
    if node.op == "reshape":
        if tangent.spec.indices == node.spec.indices:
            return tangent
        return reshape(tangent, node.spec.indices)
    if node.op == "slice":
        return slice_tensor(tangent, node.attrs["ranges"])
    if node.op == "gather":
        return gather(tangent, node.attrs["axis"], node.attrs["positions"])
    if node.op == "indexed_gather":
        axis = node.attrs["axis"]
        return indexed_gather(
            tangent, axis, node.attrs["positions"], node.spec.indices[axis]
        )
    if node.op == "scatter_add":
        axis = node.attrs["axis"]
        return scatter_add(
            tangent, axis, node.attrs["positions"], node.spec.indices[axis]
        )
    if node.op == "segment_sum":
        axis = node.attrs["axis"]
        return segment_sum(
            tangent, axis, node.attrs["offsets"], node.spec.indices[axis]
        )
    if node.op == "runtime_segment_sum":
        axis = node.attrs["axis"]
        return runtime_segment_sum(
            tangent, node.inputs[1], axis, node.spec.indices[axis]
        )
    if node.op == "runtime_segment_broadcast":
        axis = node.attrs["axis"]
        return runtime_segment_broadcast(
            tangent, node.inputs[1], axis, node.spec.indices[axis]
        )
    if node.op == "runtime_indexed_select":
        return runtime_indexed_select(
            tangent,
            tuple(zip(node.attrs["axes"], node.inputs[1:], strict=True)),
            node.spec.indices[0],
        )
    if node.op == "runtime_indexed_scatter_add":
        return runtime_indexed_scatter_add(
            tangent,
            tuple(zip(node.attrs["axes"], node.inputs[1:], strict=True)),
            node.spec.indices,
        )
    if node.op == "runtime_cartesian_select":
        return runtime_cartesian_select(
            tangent,
            tuple(
                (axis, mapping, node.spec.indices[axis])
                for axis, mapping in zip(
                    node.attrs["axes"], node.inputs[1:], strict=True
                )
            ),
        )
    if node.op == "runtime_cartesian_scatter_add":
        return runtime_cartesian_scatter_add(
            tangent,
            tuple(zip(node.attrs["axes"], node.inputs[1:], strict=True)),
            node.spec.indices,
        )
    if node.op == "reduce":
        return reduce_sum(tangent, node.attrs["axes"])
    if node.op == "stop_gradient":
        return None
    if node.op == "broadcast":
        return broadcast(tangent, node.spec.indices, node.attrs["axes"])
    raise ValueError(f"no demand-driven JVP rule for primitive: {node.op}")


def _vjp_einsum(
    node: Node, bar: Node, active: tuple[bool, ...], *, max_elements: int
) -> list[Node | None]:
    """Build only requested operand adjoints, including diagonal embeddings."""
    labels = node.attrs["labels"]
    output = node.attrs["output"]
    coefficient = _coefficient(node.attrs["coefficient"])
    all_labels = [
        label for operand_labels in labels for label in operand_labels
    ] + list(output)
    next_label = max(all_labels, default=-1) + 1
    contributions = []
    for differentiated, operand_labels in enumerate(labels):
        if not active[differentiated]:
            contributions.append(None)
            continue
        operand = node.inputs[differentiated]
        occurrences = {}
        for axis, label in enumerate(operand_labels):
            occurrences.setdefault(label, []).append(axis)
        fresh = [0] * len(operand_labels)
        first = {}
        for label, axes in occurrences.items():
            if len(axes) == 1:
                fresh[axes[0]] = label
                first[label] = label
            else:
                for axis in axes:
                    fresh[axis] = next_label
                    next_label += 1
                first[label] = fresh[axes[0]]
        adjusted = {}
        for index, other_labels in enumerate(labels):
            if index != differentiated:
                adjusted[index] = tuple(
                    first.get(label, label) for label in other_labels
                )
        identity_nodes, identity_labels = [], []
        for axes in occurrences.values():
            for left_axis, right_axis in pairwise(axes):
                identity_nodes.append(
                    _identity_constant(
                        operand.spec.indices[left_axis],
                        operand.spec.dtype,
                        operand.spec.representation,
                        max_elements=max_elements,
                    )
                )
                identity_labels.append((fresh[left_axis], fresh[right_axis]))
        # A diagonal label can survive in the primal output. Its cotangent
        # axis must follow the same renaming as the other operand axes.
        bar_labels = tuple(first.get(label, label) for label in output)
        present = set(bar_labels)
        for other_labels in adjusted.values():
            present.update(other_labels)
        for pair in identity_labels:
            present.update(pair)
        missing = [label for label in fresh if label not in present]
        missing_axes = [axis for axis, label in enumerate(fresh) if label in missing]
        equation_labels = [bar_labels]
        operands = [bar]
        for index in range(len(labels)):
            if index != differentiated:
                equation_labels.append(adjusted[index])
                operands.append(node.inputs[index])
        for pair, identity in zip(identity_labels, identity_nodes, strict=True):
            equation_labels.append(pair)
            operands.append(identity)
        ones = _constant_ones_for_axes(operand, missing_axes, max_elements=max_elements)
        if ones is not None:
            equation_labels.append(tuple(missing))
            operands.append(ones)
        contributions.append(
            einsum(
                _equation(equation_labels, tuple(fresh)),
                *operands,
                coefficient=coefficient,
            )
        )
    return contributions


def _slice_vjp_node(node: Node, bar: Node, *, max_elements: int) -> Node:
    """Adjoint of a unit-step contiguous slice, skipping unsliced identity axes."""
    del max_elements  # scatter_add is structural and allocates no incidence matrix.
    result = bar
    target_indices = node.inputs[0].spec.indices
    for axis, (start, stop) in enumerate(node.attrs["ranges"]):
        if start == 0 and stop == target_indices[axis].extent:
            continue
        result = scatter_add(
            result,
            axis,
            tuple(range(start, stop)),
            target_indices[axis],
        )
    if result.spec.indices != target_indices:
        result = reshape(result, target_indices)
    return result


def _vjp_graph(
    node: Node, bar: Node, active: tuple[bool, ...], *, max_elements: int
) -> list[Node | None]:
    """Build active operand adjoints; prune before allocating any constants.

    Filtering afterward can exceed the element budget for an unrequested
    diagonal/scatter adjoint even when the requested derivative is scalar.
    """
    if not any(active):
        return [None] * len(node.inputs)
    if node.op == "cast":
        return [cast(bar, node.inputs[0].spec.dtype)]
    if node.op in TRANSCENDENTALS:
        return [_transcendental_partial(node, bar)]
    if node.op == "add":
        return [
            _scale(bar, coefficient) if needed else None
            for coefficient, needed in zip(
                node.attrs["coefficients"], active, strict=True
            )
        ]
    if node.op == "multiply":
        return [
            multiply(bar, node.inputs[1]) if active[0] else None,
            multiply(bar, node.inputs[0]) if active[1] else None,
        ]
    if node.op == "divide":
        numerator, denominator = node.inputs
        denominator_bar = None
        if active[1]:
            zero = _zero_like(bar)
            denominator_bar = scaled_bilinear(
                zero, zero, bar, numerator, denominator, denominator
            )
        return [
            divide(bar, denominator) if active[0] else None,
            denominator_bar,
        ]
    if node.op == "cubic_spline_1d":
        if active[1]:
            raise ValueError("cubic_spline_1d coeffs table is non-differentiable")
        if not active[0]:
            return [None, None]
        deriv = int(node.attrs["deriv"])
        if deriv >= 3:
            return [None, None]
        slope = cubic_spline_1d(
            node.inputs[0],
            node.inputs[1],
            Fraction(*node.attrs["lower"]),
            Fraction(*node.attrs["inv_step"]),
            deriv=deriv + 1,
        )
        prod_node = multiply(bar, slope)
        bar_x = reduce_sum(prod_node, (len(node.inputs[0].spec.indices),))
        return [bar_x, None]
    if node.op == "atan2":
        y, x = node.inputs
        cos_t, sin_t = cos(node), sin(node)
        radius = add(multiply(x, cos_t), multiply(y, sin_t))
        one = broadcast(
            constant(
                1,
                TensorSpec(
                    dtype=node.spec.dtype,
                    representation=node.spec.representation,
                    role="constant",
                ),
            ),
            node.spec.indices,
            (),
        )
        zero = _zero_like(bar)
        return [
            scaled_bilinear(bar, cos_t, zero, zero, radius, one) if active[0] else None,
            scaled_bilinear(zero, zero, bar, sin_t, radius, one) if active[1] else None,
        ]
    if node.op == "scaled_bilinear":
        return [
            _scaled_partial(node, bar, index) if needed else None
            for index, needed in enumerate(active)
        ]
    if node.op == "einsum":
        return _vjp_einsum(node, bar, active, max_elements=max_elements)
    if node.op == "transpose":
        inverse = _inverse_permutation(node.attrs["axes"])
        if inverse == tuple(range(len(inverse))):
            return [bar]
        return [transpose(bar, inverse)]
    if node.op == "reshape":
        target_indices = node.inputs[0].spec.indices
        if bar.spec.indices == target_indices:
            return [bar]
        return [reshape(bar, target_indices)]
    if node.op == "concat":
        results: list[Node | None] = []
        for child, ranges, needed in zip(
            node.inputs, concat_ranges(node), active, strict=True
        ):
            if not needed:
                results.append(None)
                continue
            sliced = slice_tensor(bar, ranges)
            results.append(
                sliced
                if sliced.spec.indices == child.spec.indices
                else reshape(sliced, child.spec.indices)
            )
        return results
    if node.op == "reduce":
        reduced = set(node.attrs["axes"])
        axes = [
            index
            for index, _ in enumerate(node.inputs[0].spec.indices)
            if index not in reduced
        ]
        return [broadcast(bar, node.inputs[0].spec.indices, tuple(axes))]
    if node.op == "stop_gradient":
        return [None]
    if node.op == "broadcast":
        axes = node.attrs["axes"]
        kept = set(axes)
        reduced = tuple(
            axis for axis in range(len(node.spec.indices)) if axis not in kept
        )
        summed = bar if not reduced else reduce_sum(bar, reduced)
        order = tuple(sorted(range(len(axes)), key=lambda axis: axes[axis]))
        inverse = _inverse_permutation(order)
        if inverse == tuple(range(len(inverse))):
            return [summed]
        return [transpose(summed, inverse)]
    if node.op == "slice":
        return [_slice_vjp_node(node, bar, max_elements=max_elements)]
    if node.op in ("gather", "indexed_gather"):
        axis = node.attrs["axis"]
        return [
            scatter_add(
                bar,
                axis,
                node.attrs["positions"],
                node.inputs[0].spec.indices[axis],
            )
        ]
    if node.op == "scatter_add":
        axis = node.attrs["axis"]
        return [
            indexed_gather(
                bar,
                axis,
                node.attrs["positions"],
                node.inputs[0].spec.indices[axis],
            )
        ]
    if node.op == "segment_sum":
        axis = node.attrs["axis"]
        offsets = node.attrs["offsets"]
        positions = tuple(
            segment
            for segment, (start, stop) in enumerate(pairwise(offsets))
            for _ in range(start, stop)
        )
        return [indexed_gather(bar, axis, positions, node.inputs[0].spec.indices[axis])]
    if node.op == "runtime_segment_sum":
        axis = node.attrs["axis"]
        return [
            runtime_segment_broadcast(
                bar, node.inputs[1], axis, node.inputs[0].spec.indices[axis]
            )
            if active[0]
            else None,
            None,
        ]
    if node.op == "runtime_segment_broadcast":
        axis = node.attrs["axis"]
        return [
            runtime_segment_sum(
                bar, node.inputs[1], axis, node.inputs[0].spec.indices[axis]
            )
            if active[0]
            else None,
            None,
        ]
    if node.op == "grouped_einsum":
        lhs, rhs, offsets = node.inputs
        if not (active[0] or active[1]):
            return [None, None, None]
        b_out = runtime_segment_broadcast(bar, offsets, 0, lhs.spec.indices[0])
        labels = node.attrs["labels"]
        out_labels = node.attrs["output"]
        synth_spec = TensorSpec(
            (lhs.spec.indices[0], *node.spec.indices[1:]),
            dtype=node.spec.dtype,
            representation=node.spec.representation,
            role="intermediate",
            differentiable=node.spec.differentiable,
        )
        synth_node = Node(
            "einsum",
            (lhs, rhs),
            synth_spec,
            tuple(
                sorted(
                    {
                        "labels": (
                            (0, *(lbl + 1 for lbl in labels[0])),
                            (0, *(lbl + 1 for lbl in labels[1])),
                        ),
                        "output": (0, *(lbl + 1 for lbl in out_labels)),
                        "coefficient": node.attrs["coefficient"],
                    }.items()
                )
            ),
        )
        g_lhs, g_rhs = _vjp_einsum(
            synth_node, b_out, (active[0], active[1]), max_elements=max_elements
        )
        return [g_lhs, g_rhs, None]
    if node.op == "runtime_indexed_select":
        result = (
            runtime_indexed_scatter_add(
                bar,
                tuple(zip(node.attrs["axes"], node.inputs[1:], strict=True)),
                node.inputs[0].spec.indices,
            )
            if active[0]
            else None
        )
        return [result, *([None] * (len(node.inputs) - 1))]
    if node.op == "runtime_indexed_scatter_add":
        result = (
            runtime_indexed_select(
                bar,
                tuple(zip(node.attrs["axes"], node.inputs[1:], strict=True)),
                node.inputs[0].spec.indices[0],
            )
            if active[0]
            else None
        )
        return [result, *([None] * (len(node.inputs) - 1))]
    if node.op in ("runtime_cartesian_select", "runtime_cartesian_scatter_add"):
        result = None
        if active[0]:
            if node.op == "runtime_cartesian_select":
                result = runtime_cartesian_scatter_add(
                    bar,
                    tuple(zip(node.attrs["axes"], node.inputs[1:], strict=True)),
                    node.inputs[0].spec.indices,
                )
            else:
                result = runtime_cartesian_select(
                    bar,
                    tuple(
                        (axis, mapping, node.inputs[0].spec.indices[axis])
                        for axis, mapping in zip(
                            node.attrs["axes"], node.inputs[1:], strict=True
                        )
                    ),
                )
        return [result, *([None] * (len(node.inputs) - 1))]
    raise ValueError(f"no demand-driven VJP rule for primitive: {node.op}")


@dataclass(frozen=True)
class JVPProgram:
    """Generated forward derivative DAG plus replay/provenance metadata."""

    program: Program
    primal_logical_hash: str
    tangent_inputs: tuple[str, ...]
    output_names: tuple[str, ...]
    input_map: Mapping[str, str]
    output_map: Mapping[str, str]
    generation_version: int = GENERATION_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(self, "tangent_inputs", tuple(self.tangent_inputs))
        object.__setattr__(self, "output_names", tuple(self.output_names))
        object.__setattr__(self, "input_map", MappingProxyType(dict(self.input_map)))
        object.__setattr__(self, "output_map", MappingProxyType(dict(self.output_map)))

    @property
    def derivative_hash(self) -> str:
        """The generated equation identity is the derivative identity."""
        return self.program.logical_hash

    def provenance(self) -> dict:
        return {
            "schema": GENERATION_SCHEMA,
            "schema_version": GENERATION_VERSION,
            "mode": "jvp",
            "primal_logical_hash": self.primal_logical_hash,
            "derivative_logical_hash": self.derivative_hash,
            "tangent_inputs": list(self.tangent_inputs),
            "output_names": list(self.output_names),
            "input_map": dict(self.input_map),
            "output_map": dict(self.output_map),
        }


@dataclass(frozen=True)
class VJPProgram:
    """Generated reverse derivative DAG plus replay/provenance metadata."""

    program: Program
    primal_logical_hash: str
    cotangent_outputs: tuple[str, ...]
    input_names: tuple[str, ...]
    input_map: Mapping[str, str]
    output_map: Mapping[str, str]
    generation_version: int = GENERATION_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(self, "cotangent_outputs", tuple(self.cotangent_outputs))
        object.__setattr__(self, "input_names", tuple(self.input_names))
        object.__setattr__(self, "input_map", MappingProxyType(dict(self.input_map)))
        object.__setattr__(self, "output_map", MappingProxyType(dict(self.output_map)))

    @property
    def derivative_hash(self) -> str:
        return self.program.logical_hash

    def provenance(self) -> dict:
        return {
            "schema": GENERATION_SCHEMA,
            "schema_version": GENERATION_VERSION,
            "mode": "vjp",
            "primal_logical_hash": self.primal_logical_hash,
            "derivative_logical_hash": self.derivative_hash,
            "cotangent_outputs": list(self.cotangent_outputs),
            "input_names": list(self.input_names),
            "input_map": dict(self.input_map),
            "output_map": dict(self.output_map),
        }


def _ancestors(roots: typing.Any) -> set[Node]:
    needed, pending = set(), list(roots)
    while pending:
        node = pending.pop()
        if node not in needed:
            needed.add(node)
            pending.extend(node.inputs)
    return needed


def _descendants_of(program: Program, roots: typing.Any) -> set[Node]:
    """Nodes that can reach one of ``roots`` through primal edges."""
    roots = set(roots)
    users = {}
    for node in program.nodes:
        if node.op == "stop_gradient":
            continue
        for operand in node.inputs:
            users.setdefault(operand, set()).add(node)
    reachable, pending = set(), list(roots)
    while pending:
        node = pending.pop()
        if node not in reachable:
            reachable.add(node)
            pending.extend(users.get(node, ()))
    return reachable


def _rebuild_node(node: Node, inputs: typing.Any) -> Node:
    """Recreate one primal primitive through its public constructor."""
    if node.op == "add":
        return add(
            *inputs,
            coefficients=(
                _coefficient(coefficient) for coefficient in node.attrs["coefficients"]
            ),
        )
    if node.op == "cast":
        return cast(inputs[0], node.spec.dtype)
    if node.op == "stop_gradient":
        return stop_gradient(inputs[0])
    if node.op in COMPARISONS:
        return compare(node.op, *inputs)
    if node.op in LOGICAL_OPS:
        return {
            "logical_and": logical_and,
            "logical_or": logical_or,
            "logical_not": logical_not,
        }[node.op](*inputs)
    if node.op == "where":
        return where(*inputs)
    if node.op == "multiply":
        return multiply(*inputs)
    if node.op == "divide":
        return divide(*inputs)
    if node.op in ("exp", "log", "sqrt", "sin", "cos", "tanh"):
        return {
            "exp": exp,
            "log": log,
            "sqrt": sqrt,
            "sin": sin,
            "cos": cos,
            "tanh": tanh,
        }[node.op](*inputs)
    if node.op == "atan2":
        return atan2(*inputs)
    if node.op == "cubic_spline_1d":
        return cubic_spline_1d(
            inputs[0],
            inputs[1],
            Fraction(*node.attrs["lower"]),
            Fraction(*node.attrs["inv_step"]),
            deriv=int(node.attrs["deriv"]),
        )
    if node.op == "power":
        return power(inputs[0], _coefficient(node.attrs["exponent"]))
    if node.op == "scaled_bilinear":
        return scaled_bilinear(*inputs)
    if node.op == "einsum":
        return einsum(
            _equation(node.attrs["labels"], node.attrs["output"]),
            *inputs,
            coefficient=_coefficient(node.attrs["coefficient"]),
        )
    if node.op == "transpose":
        return transpose(inputs[0], node.attrs["axes"])
    if node.op == "reshape":
        return reshape(inputs[0], node.spec.indices)
    if node.op == "concat":
        axis = node.attrs["axis"]
        return concat(tuple(inputs), axis, node.spec.indices[axis])
    if node.op == "slice":
        return slice_tensor(inputs[0], node.attrs["ranges"])
    if node.op == "gather":
        return gather(inputs[0], node.attrs["axis"], node.attrs["positions"])
    if node.op == "indexed_gather":
        axis = node.attrs["axis"]
        return indexed_gather(
            inputs[0], axis, node.attrs["positions"], node.spec.indices[axis]
        )
    if node.op == "scatter_add":
        axis = node.attrs["axis"]
        return scatter_add(
            inputs[0], axis, node.attrs["positions"], node.spec.indices[axis]
        )
    if node.op == "segment_sum":
        axis = node.attrs["axis"]
        return segment_sum(
            inputs[0], axis, node.attrs["offsets"], node.spec.indices[axis]
        )
    if node.op == "runtime_segment_sum":
        axis = node.attrs["axis"]
        return runtime_segment_sum(inputs[0], inputs[1], axis, node.spec.indices[axis])
    if node.op == "runtime_segment_broadcast":
        axis = node.attrs["axis"]
        return runtime_segment_broadcast(
            inputs[0], inputs[1], axis, node.spec.indices[axis]
        )
    if node.op == "grouped_einsum":
        eq = _grouped_einsum_equation(node.attrs["labels"], node.attrs["output"])
        return grouped_einsum(
            eq,
            inputs[0],
            inputs[1],
            inputs[2],
            node.spec.indices[0],
            coefficient=Fraction(*node.attrs["coefficient"]),
        )
    if node.op == "runtime_indexed_select":
        return runtime_indexed_select(
            inputs[0],
            tuple(zip(node.attrs["axes"], inputs[1:], strict=True)),
            node.spec.indices[0],
        )
    if node.op == "runtime_indexed_scatter_add":
        return runtime_indexed_scatter_add(
            inputs[0],
            tuple(zip(node.attrs["axes"], inputs[1:], strict=True)),
            node.spec.indices,
        )
    if node.op == "runtime_indexed_max":
        return runtime_indexed_max(
            inputs[0],
            inputs[1],
            tuple(zip(node.attrs["axes"], inputs[2:], strict=True)),
        )
    if node.op == "runtime_cartesian_select":
        return runtime_cartesian_select(
            inputs[0],
            tuple(
                (axis, mapping, node.spec.indices[axis])
                for axis, mapping in zip(node.attrs["axes"], inputs[1:], strict=True)
            ),
        )
    if node.op == "runtime_cartesian_scatter_add":
        return runtime_cartesian_scatter_add(
            inputs[0],
            tuple(zip(node.attrs["axes"], inputs[1:], strict=True)),
            node.spec.indices,
        )
    if node.op == "reduce":
        return reduce_sum(inputs[0], node.attrs["axes"])
    if node.op == "broadcast":
        return broadcast(inputs[0], node.spec.indices, node.attrs["axes"])
    raise ValueError(f"cannot rebuild primitive: {node.op}")


def _rebuild(
    program: Program,
    replacements: Mapping[Node, Node],
    *,
    extra_definitions: typing.Any = (),
    provenance: typing.Any = None,
) -> Program:
    """Rebuild a primal DAG with selected input definitions substituted."""
    mapping = {}
    for node in program.nodes:
        if node in replacements:
            mapping[node] = replacements[node]
        elif node.op in ("input", "constant"):
            mapping[node] = node
        else:
            mapping[node] = _rebuild_node(
                node, tuple(mapping[operand] for operand in node.inputs)
            )
    definitions = tuple(dict.fromkeys([*mapping.values(), *extra_definitions]))
    return Program(
        {name: mapping[node] for name, node in program.outputs.items()},
        definitions,
        program.provenance if provenance is None else provenance,
    )


def _layout_hash(layout: PackedLayout) -> str:
    encoded = json.dumps(layout.to_payload(), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


def _unpack_dag(original: Node, layout: PackedLayout) -> typing.Any:
    """Create packed input -> dense unpack DAG and its definitions."""
    dense_size = original.spec.size
    packed_space = IndexSpace(f"packed_{original.attrs['name']}", "batch", layout.size)
    packed_spec = TensorSpec(
        (Index("packed", packed_space),),
        dtype=original.spec.dtype,
        role=original.spec.role,
        representation=original.spec.representation,
        differentiable=True,
    )
    packed_input = input_tensor(original.attrs["name"], packed_spec)
    constant_spec = replace(
        original.spec,
        role="constant",
        symmetries=(),
        differentiable=False,
    )
    if layout.size == 0:
        dense = constant((0,) * dense_size, constant_spec)
        return packed_input, dense, (packed_input, dense)
    positions = tuple(
        layout.dense_to_packed[coordinate] if layout.signs[coordinate] else 0
        for coordinate in range(dense_size)
    )
    gathered = gather(packed_input, 0, positions)
    reshaped = reshape(gathered, original.spec.indices)
    signs = constant(tuple(layout.signs), constant_spec)
    dense = multiply(reshaped, signs)
    return packed_input, dense, (packed_input, gathered, reshaped, signs, dense)


def _expand_packed_inputs(program: Program, packed: Mapping) -> tuple[Program, dict]:
    """Replace packed parameters with explicit dense unpack DAGs."""
    if not packed:
        return program, {}
    from .packing import PackedLayout

    inputs = _input_nodes(program)
    replacements, extra_definitions, layouts = {}, [], {}
    for name, layout in packed.items():
        if not isinstance(name, str) or name not in inputs:
            raise ValueError(f"unknown packed input: {name!r}")
        if not isinstance(layout, PackedLayout):
            raise TypeError("packed layouts must be PackedLayout objects")
        original = inputs[name]
        if not original.spec.differentiable:
            raise ValueError(f"packed input {name} is not differentiable")
        if layout.spec != original.spec:
            raise ValueError(
                f"packed layout for {name} does not match the primal input spec"
            )
        _packed_input, dense, nodes = _unpack_dag(original, layout)
        # All SSA occurrences read the same packed feed. Replace retained
        # dead definitions too, or Program would see dense and packed specs
        # for the same public name after rebuilding.
        replacements.update(
            (node, dense)
            for node in program.nodes
            if node.op == "input" and node.attrs["name"] == name
        )
        extra_definitions.extend(nodes)
        layouts[name] = layout
    provenance = {
        **program.provenance,
        "packed_inputs": {
            name: _layout_hash(layout) for name, layout in sorted(layouts.items())
        },
    }
    return (
        _rebuild(
            program,
            replacements,
            extra_definitions=extra_definitions,
            provenance=provenance,
        ),
        layouts,
    )


def _inverse_weights_constant(node: Node, layout: PackedLayout) -> Node:
    """Exact diagonal inverse packed metric for the weighted adjoint."""
    values = tuple(Fraction(1, weight) for weight in layout.weights)
    return constant(
        values,
        TensorSpec(
            node.spec.indices,
            dtype=node.spec.dtype,
            representation=node.spec.representation,
            role="constant",
        ),
    )


def _dense_symmetry_adjoint(bar: Node, spec: TensorSpec) -> Node:
    """Orthogonally project a dense cotangent onto a signed symmetry space.

    Average the finite signed permutation group, not only its generators:
    generators may not commute. This is the dense equivalent of
    unpack(unpack_transpose(bar)) without a coordinate-sized incidence matrix.
    Opposite signs for one permutation describe a structural zero space.
    Bound symbolic group expansion independently of tensor dimensions.
    """
    identity = tuple(range(len(spec.indices)))
    group = {(identity, 1)}
    pending = [(identity, 1)]
    while pending:
        permutation, sign = pending.pop()
        for symmetry in spec.symmetries:
            item = (
                tuple(permutation[axis] for axis in symmetry.permutation),
                sign * symmetry.sign,
            )
            if item not in group:
                if len(group) >= 4096:
                    raise ValueError(
                        "dense symmetry projector exceeds 4096 signed permutations"
                    )
                group.add(item)
                pending.append(item)
    ordered = sorted(group)
    return add(
        *(bar if axes == identity else transpose(bar, axes) for axes, _ in ordered),
        coefficients=(Fraction(sign, len(group)) for _, sign in ordered),
    )


def _external_mask_validation(values: typing.Iterable[Node]) -> Node:
    """Retain eager domains without summing potentially huge finite values."""
    guards = []
    target_dtype: str | None = None
    for value in values:
        if target_dtype is None:
            target_dtype = value.spec.dtype
        zero = _zero_like(value)
        reduced = reduce_sum(zero, tuple(range(len(zero.spec.indices))))
        if reduced.spec.dtype != target_dtype:
            reduced = cast(reduced, target_dtype)
        guards.append(reduced)
    dtype = "float64" if target_dtype is None else target_dtype
    validation = _combine(
        [constant(1, TensorSpec(dtype=dtype, role="constant")), *guards]
    )
    assert validation is not None
    return validation


def _external_mask_zero_forward(program: Program) -> list[Node]:
    """Reuse forward rules with zero directions to check every live AD domain."""
    from .autodiff import _real_derivative_nodes

    needed = _real_derivative_nodes(program)
    tangents: dict[Node, Node] = {}
    for node in program.live_nodes:
        if node not in needed:
            continue
        if node.op in ("input", "constant", "stop_gradient"):
            tangent = _zero_like(node)
        elif node.op == "where":
            condition, left, right = node.inputs
            tangent = where(condition, tangents[left], tangents[right])
        else:
            tangent = _jvp_graph(
                node, [tangents.get(operand) for operand in node.inputs]
            )
            if tangent is None:
                raise ValueError(
                    "external-mask validation requires real forward values"
                )
        tangents[node] = tangent
    return [
        value for root in program.outputs.values() for value in (root, tangents[root])
    ]


def _validate_external_mask_inputs(
    program: Program,
    inputs: Mapping[str, Node],
    mode: str,
    *,
    allow_comparison_where: bool = False,
) -> None:
    """Qualify requested real inputs even when disconnected from primal outputs."""
    from .autodiff import _validate_reference_context

    if any(node.spec.dtype not in ("float32", "float64") for node in inputs.values()):
        raise ValueError(
            f"generated external-mask {mode} requires float32 or float64 real arrays"
        )
    _validate_reference_context(
        Program(
            {
                **{
                    f"primal_{i}": node
                    for i, node in enumerate(program.outputs.values())
                },
                **{f"input_{i}": node for i, node in enumerate(inputs.values())},
            },
            program.definitions,
        ),
        allow_comparison_where=allow_comparison_where,
    )


def linearize(
    program: Program,
    tangent_inputs: typing.Any,
    *,
    outputs: typing.Any = None,
    packed: typing.Any = None,
    max_elements: int = DEFAULT_MAX_ELEMENTS,
    allow_external_mask_where: bool = False,
    allow_comparison_where: bool = False,
) -> JVPProgram:
    """Generate a demand-driven forward derivative :class:`Program`.

    The generated program takes the original inputs plus ``d_<name>`` tangent
    inputs and returns ``d_<output>`` tangents.  Only requested tangent inputs
    and output tangents are generated.

    ``allow_comparison_where`` also admits primal comparison selectors without
    differentiating Boolean edges. At switches the selected branch defines the
    reported value; no differentiability claim is made.

    ``allow_external_mask_where`` explicitly admits first-order fixed external
    Boolean selectors on generic FP64 arrays. This domain retains every live
    primal and forward-domain check, including unreturned outputs and zero
    directions. Its native qualification is the materializing CPU owner only.
    """
    if not isinstance(program, Program):
        raise TypeError("linearize requires a Program")
    if type(max_elements) is not int or max_elements < 0:
        raise ValueError("max_elements must be a nonnegative integer")
    if type(allow_external_mask_where) is not bool:
        raise TypeError("allow_external_mask_where must be Boolean")
    if type(allow_comparison_where) is not bool:
        raise TypeError("allow_comparison_where must be Boolean")
    primal_hash = program.logical_hash
    program, _layouts = (
        _expand_packed_inputs(program, packed) if packed else (program, {})
    )
    selected_outputs = _select_names(program.outputs, outputs, "output")
    needed = _ancestors(selected_outputs.values())
    if any(node.spec.is_complex for node in program.live_nodes):
        raise ValueError(
            "complex TensorIR programs are not directly differentiable in real AD; "
            "lower with lower_complex_to_real() first"
        )
    external_where = (allow_external_mask_where or allow_comparison_where) and any(
        node.op == "where" for node in program.live_nodes
    )
    if external_where:
        # Reuse the reference domain proof, never widen AD_PRIMITIVES. Further
        # restrict this consumer to the actually qualified FP64 generation domain.
        from .autodiff import _validate_reference_context

        _validate_reference_context(
            program, allow_comparison_where=allow_comparison_where
        )
        if any(
            node.spec.dtype not in ("bool", "int64", "float32", "float64")
            for node in program.live_nodes
        ):
            raise ValueError(
                "generated external-mask JVP requires float32 or float64 real arrays"
            )
        if packed or any(key.startswith("precision_") for key in program.provenance):
            raise ValueError(
                "generated external-mask JVP does not admit packed or precision policies"
            )
        if any(
            program.provenance.get(key)
            for key in (
                "external_mask_where_jvp",
                "external_mask_where_vjp",
                "comparison_where_jvp",
                "comparison_where_vjp",
            )
        ):
            raise ValueError("higher-order external-mask generation is unsupported")
        needed = set(program.live_nodes)
    elif any(node.spec.dtype == "bool" for node in needed):
        raise ValueError("Boolean TensorIR data and comparisons are non-differentiable")
    inputs = _input_nodes(program)
    requested = _select_names(
        {name: node for name, node in inputs.items() if node.spec.differentiable},
        tangent_inputs,
        "tangent input",
    )
    if external_where and not requested:
        raise ValueError("external-mask JVP requires a declared differentiable input")
    if external_where:
        _validate_external_mask_inputs(
            program, requested, "JVP", allow_comparison_where=allow_comparison_where
        )
    tangent_nodes = {}
    for name, node in requested.items():
        generated = f"{TANGENT_PREFIX}{name}"
        if generated in inputs or generated in program.outputs:
            raise ValueError(
                f"generated tangent name collides with input/output: {generated}"
            )
        tangent_nodes[name] = _derivative_input(node, generated)
    if external_where:
        from .autodiff import _real_derivative_nodes

        derivative_nodes = _real_derivative_nodes(program)
    else:
        # Stop forward tangent traversal at stop_gradient boundaries while keeping
        # stopped primal ancestors alive in the generated forward graph.
        derivative_nodes = set()
        pending_diff = list(selected_outputs.values())
        while pending_diff:
            current = pending_diff.pop()
            if current in derivative_nodes:
                continue
            derivative_nodes.add(current)
            if current.op != "stop_gradient":
                pending_diff.extend(current.inputs)
    tangents: dict[Node, Node | None] = {}
    generated_nodes = []
    for node in program.nodes:
        if node not in needed:
            continue
        if node not in derivative_nodes:
            continue
        if node.op == "input":
            tangent = tangent_nodes.get(node.attrs["name"])
            if external_where and tangent is None:
                tangent = _zero_like(node)
        elif node.op in ("constant", "stop_gradient"):
            tangent = _zero_like(node) if external_where else None
        elif external_where and node.op == "where":
            condition, left, right = node.inputs
            left_tangent, right_tangent = tangents[left], tangents[right]
            if left_tangent is None or right_tangent is None:
                raise ValueError("external-mask JVP requires real branch tangents")
            tangent = where(condition, left_tangent, right_tangent)
        else:
            tangent = _jvp_graph(
                node, [tangents.get(operand) for operand in node.inputs]
            )
        tangents[node] = tangent
        if tangent is not None:
            generated_nodes.append(tangent)
    validation = None
    if external_where:
        # Zero BEFORE reduction: reducing the primal itself could overflow despite
        # every primal element being finite. Output edges retain eager validation
        # through serialization, CSE/DCE and empty requested-output shapes.
        validation_values = []
        for root in program.outputs.values():
            root_tangent = tangents[root]
            if root_tangent is None:
                raise ValueError("external-mask JVP requires live output tangents")
            validation_values.extend((root, root_tangent))
        # Attach validation with an exact +1 multiplier. Adding a zero guard
        # to the tangent would turn a selected -0.0 into +0.0; multiplication
        # preserves every finite FP64 value, including signed zero/subnormals.
        if allow_comparison_where:
            # Even predicate-only and disconnected requested directions must be
            # checked when replaying a serialized derivative without the facade.
            validation_values.extend(tangent_nodes.values())
        validation = _external_mask_validation(validation_values)
    derivative_outputs = {}
    output_map = {}
    for name, node in selected_outputs.items():
        tangent = tangents[node]
        if tangent is None:
            tangent = _zero_like(node)
            generated_nodes.append(tangent)
        if external_where:
            if validation is None:
                raise ValueError("external-mask JVP requires live-domain validation")
            scale = (
                validation
                if validation.spec.dtype == tangent.spec.dtype
                else cast(validation, tangent.spec.dtype)
            )
            tangent = multiply(tangent, broadcast(scale, tangent.spec.indices, ()))
            generated_nodes.append(tangent)
        derivative_name = f"{TANGENT_PREFIX}{name}"
        derivative_outputs[derivative_name] = tangent
        output_map[derivative_name] = name
    definitions = tuple(
        dict.fromkeys([*program.nodes, *tangent_nodes.values(), *generated_nodes])
    )
    generated_program = Program(
        derivative_outputs,
        definitions,
        provenance={
            "schema": GENERATION_SCHEMA,
            "schema_version": GENERATION_VERSION,
            "mode": "jvp",
            "primal_logical_hash": primal_hash,
            "tangent_inputs": sorted(requested),
            "output_names": sorted(selected_outputs),
            "packed_inputs": program.provenance.get("packed_inputs", {}),
            "generation": "demand-driven",
            **derivative_precision_provenance(program),
            **(
                {
                    (
                        "comparison_where_jvp"
                        if allow_comparison_where
                        else "external_mask_where_jvp"
                    ): {
                        "version": 1,
                        "domain": (
                            "primal-comparison-generic-finite-fp64"
                            if allow_comparison_where
                            else "fixed-external-mask-generic-finite-fp64"
                        ),
                        "native_qualification": "materializing-cpu-only",
                        "validation": "all-live-primal-and-forward-domains",
                    }
                }
                if external_where
                else {}
            ),
        },
    )
    if external_where:
        # The result is a first-order execution artifact, not a new AD input
        # space. Keep this boundary in typed feeds so reconstruction without
        # descriptive provenance cannot turn it into an unqualified higher order.
        generated_program = _rebuild(
            generated_program,
            {
                node: input_tensor(
                    node.attrs["name"], replace(node.spec, differentiable=False)
                )
                for node in generated_program.nodes
                if node.op == "input" and node.spec.differentiable
            },
        )
    return JVPProgram(
        generated_program,
        primal_hash,
        tuple(sorted(requested)),
        tuple(sorted(selected_outputs)),
        {f"{TANGENT_PREFIX}{name}": name for name in sorted(requested)},
        output_map,
    )


def transpose_program(
    program: Program,
    cotangent_outputs: typing.Any,
    *,
    inputs: typing.Any = None,
    packed: typing.Any = None,
    max_elements: int = DEFAULT_MAX_ELEMENTS,
    allow_external_mask_where: bool = False,
    allow_comparison_where: bool = False,
) -> VJPProgram:
    """Generate a demand-driven reverse derivative :class:`Program`.

    The generated program takes the original inputs plus ``bar_<output>``
    cotangent inputs and returns ``bar_<input>`` cotangents.  Reverse programs
    are generated only for primal nodes on a path from a requested input to a
    requested output.

    ``allow_comparison_where`` additionally admits primal comparison selectors,
    propagating adjoints only through real branch edges.

    ``allow_external_mask_where`` admits first-order fixed external Boolean
    selectors on generic finite FP64 arrays. It preserves all live primal and
    forward domains plus every requested cotangent feed. Native qualification
    is the materializing CPU owner only; selectors have no adjoints.
    """
    if not isinstance(program, Program):
        raise TypeError("transpose_program requires a Program")
    if type(max_elements) is not int or max_elements < 0:
        raise ValueError("max_elements must be a nonnegative integer")
    if type(allow_external_mask_where) is not bool:
        raise TypeError("allow_external_mask_where must be Boolean")
    if type(allow_comparison_where) is not bool:
        raise TypeError("allow_comparison_where must be Boolean")
    primal_hash = program.logical_hash
    program, layouts = (
        _expand_packed_inputs(program, packed) if packed else (program, {})
    )
    selected_outputs = _select_names(
        program.outputs, cotangent_outputs, "cotangent output"
    )
    needed = _ancestors(selected_outputs.values())
    if any(node.spec.is_complex for node in program.live_nodes):
        raise ValueError(
            "complex TensorIR programs are not directly differentiable in real AD; "
            "lower with lower_complex_to_real() first"
        )
    external_where = (allow_external_mask_where or allow_comparison_where) and any(
        node.op == "where" for node in program.live_nodes
    )
    if external_where:
        from .autodiff import _validate_reference_context

        _validate_reference_context(
            program, allow_comparison_where=allow_comparison_where
        )
        if any(
            node.spec.dtype not in ("bool", "int64", "float32", "float64")
            for node in program.live_nodes
        ):
            raise ValueError(
                "generated external-mask VJP requires float32 or float64 real arrays"
            )
        if packed or any(key.startswith("precision_") for key in program.provenance):
            raise ValueError(
                "generated external-mask VJP does not admit packed or precision policies"
            )
        if any(
            program.provenance.get(key)
            for key in (
                "external_mask_where_jvp",
                "external_mask_where_vjp",
                "comparison_where_jvp",
                "comparison_where_vjp",
            )
        ):
            raise ValueError("higher-order external-mask generation is unsupported")
        needed = set(program.live_nodes)
    elif any(node.spec.dtype == "bool" for node in needed):
        raise ValueError("Boolean TensorIR data and comparisons are non-differentiable")
    differentiable = {
        name: node
        for name, node in _input_nodes(program).items()
        if node.spec.differentiable
    }
    selected_inputs = _select_names(differentiable, inputs, "input")
    if external_where:
        _validate_external_mask_inputs(
            program,
            selected_inputs,
            "VJP",
            allow_comparison_where=allow_comparison_where,
        )
    groups = _input_groups(program)
    roots = (node for name in selected_inputs for node in groups[name])
    relevant = needed & _descendants_of(program, roots)
    bar_terms: dict[Node, list[Node]] = {}
    cotangent_nodes: list[Node] = []
    for name, node in selected_outputs.items():
        generated = f"{COTANGENT_PREFIX}{name}"
        if generated in _input_nodes(program) or generated in program.outputs:
            raise ValueError(
                f"generated cotangent name collides with input/output: {generated}"
            )
        cotangent = _derivative_input(node, generated)
        cotangent_nodes.append(cotangent)
        bar_terms.setdefault(node, []).append(cotangent)
    generated_nodes: list[Node] = list(cotangent_nodes)
    unwrapped_adds: set[Node] = set()
    for node in reversed(program.nodes):
        if node not in relevant or node.op in ("input", "constant"):
            continue
        terms = bar_terms.get(node)
        if not terms:
            continue
        bar = _combine(terms, unwrapped=unwrapped_adds)
        assert bar is not None
        if len(terms) > 1:
            generated_nodes.append(bar)
        active = tuple(operand in relevant for operand in node.inputs)
        if external_where and node.op == "where":
            condition = node.inputs[0]
            zero = broadcast(
                constant(0, TensorSpec(dtype=bar.spec.dtype, role="constant")),
                bar.spec.indices,
                (),
            )
            contributions = [
                None,
                where(condition, bar, zero) if active[1] else None,
                where(condition, zero, bar) if active[2] else None,
            ]
        else:
            contributions = _vjp_graph(node, bar, active, max_elements=max_elements)
        for operand, contribution in zip(node.inputs, contributions, strict=True):
            if contribution is None:
                continue
            generated_nodes.append(contribution)
            bar_terms.setdefault(operand, []).append(contribution)
    validation = (
        _external_mask_validation(
            [*_external_mask_zero_forward(program), *cotangent_nodes]
        )
        if external_where
        else None
    )
    derivative_outputs = {}
    output_map = {}
    for name, node in selected_inputs.items():
        all_terms = [
            term for operand in groups[name] for term in bar_terms.get(operand, ())
        ]
        bar = _combine(all_terms, unwrapped=unwrapped_adds)
        if bar is None:
            bar = _zero_like(node)
            generated_nodes.append(bar)
        elif len(all_terms) > 1:
            generated_nodes.append(bar)
        if name in layouts:
            inverse = _inverse_weights_constant(node, layouts[name])
            bar = multiply(bar, inverse)
            generated_nodes.extend([inverse, bar])
        elif node.spec.symmetries:
            bar = _dense_symmetry_adjoint(bar, node.spec)
            generated_nodes.append(bar)
        if external_where:
            assert validation is not None
            scale = (
                validation
                if validation.spec.dtype == bar.spec.dtype
                else cast(validation, bar.spec.dtype)
            )
            bar = multiply(bar, broadcast(scale, bar.spec.indices, ()))
            generated_nodes.append(bar)
        derivative_name = f"{COTANGENT_PREFIX}{name}"
        derivative_outputs[derivative_name] = bar
        output_map[derivative_name] = name
    if unwrapped_adds:
        # Prune single-operand scaled adds that `_combine` folded directly into
        # multi-operand sums unless another kept node or output still uses them.
        referenced = set(derivative_outputs.values())
        for gnode in generated_nodes:
            if gnode not in unwrapped_adds:
                referenced.update(gnode.inputs)
        generated_nodes = [
            gnode
            for gnode in generated_nodes
            if gnode not in unwrapped_adds or gnode in referenced
        ]
    definitions = tuple(dict.fromkeys([*program.nodes, *generated_nodes]))
    generated_program = Program(
        derivative_outputs,
        definitions,
        provenance={
            "schema": GENERATION_SCHEMA,
            "schema_version": GENERATION_VERSION,
            "mode": "vjp",
            "primal_logical_hash": primal_hash,
            "cotangent_outputs": sorted(selected_outputs),
            "input_names": sorted(selected_inputs),
            "packed_inputs": program.provenance.get("packed_inputs", {}),
            "generation": "demand-driven",
            **derivative_precision_provenance(program),
            **(
                {
                    (
                        "comparison_where_vjp"
                        if allow_comparison_where
                        else "external_mask_where_vjp"
                    ): {
                        "version": 1,
                        "domain": (
                            "primal-comparison-generic-finite-fp64"
                            if allow_comparison_where
                            else "fixed-external-mask-generic-finite-fp64"
                        ),
                        "native_qualification": "materializing-cpu-only",
                        "validation": "all-live-primal-and-forward-domains-and-cotangent-feeds",
                    }
                }
                if external_where
                else {}
            ),
        },
    )
    if external_where:
        generated_program = _rebuild(
            generated_program,
            {
                node: input_tensor(
                    node.attrs["name"], replace(node.spec, differentiable=False)
                )
                for node in generated_program.nodes
                if node.op == "input" and node.spec.differentiable
            },
        )
    return VJPProgram(
        generated_program,
        primal_hash,
        tuple(sorted(selected_outputs)),
        tuple(sorted(selected_inputs)),
        {f"{COTANGENT_PREFIX}{name}": name for name in sorted(selected_outputs)},
        {f"{COTANGENT_PREFIX}{name}": name for name in sorted(selected_inputs)},
    )
