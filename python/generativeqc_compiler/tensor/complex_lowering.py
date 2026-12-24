"""Real-split lowering pass from complex TensorIR to real float32/float64 TensorIR.

This pass lowers complex64/complex128 TensorIR nodes (including complex einsums,
conjugation, Hermitian Bloch contractions, and complex exponentials) into the
shared real TensorIR without duplicating real optimization, CPU, or CUDA backends.
"""

from __future__ import annotations

import itertools
import typing
from fractions import Fraction

import numpy as np

if typing.TYPE_CHECKING:
    from collections.abc import Mapping

from .ir import (
    Node,
    add,
    broadcast,
    cast,
    concat,
    constant,
    cos,
    divide,
    exp,
    gather,
    indexed_gather,
    input_tensor,
    multiply,
    reduce_sum,
    reshape,
    scatter_add,
    segment_sum,
    sin,
    slice_tensor,
    stop_gradient,
    transpose,
)
from .program import Program
from .types import Symmetry, TensorSpec


def _real_spec(spec: TensorSpec, *, imag_part: bool = False) -> TensorSpec:
    """Construct the real-component TensorSpec for one complex tensor half."""
    syms = tuple(
        Symmetry(
            s.permutation,
            -s.sign if (imag_part and s.conjugate) else s.sign,
            conjugate=False,
        )
        for s in spec.symmetries
    )
    return TensorSpec(
        spec.indices,
        dtype=spec.real_dtype,
        symmetries=syms,
        representation=spec.representation,
        role=spec.role,
        differentiable=spec.differentiable,
    )


def _zero_like(node: Node) -> Node:
    """Create an identically-shaped zero tensor matching a real node's spec."""
    return add(node, node, coefficients=(1, -1))


def lower_complex_to_real(program: Program) -> Program:
    """Lower a complex-valued TensorIR Program into an equivalent real-only Program.

    Each complex input ``x`` is split into two real inputs ``x__re`` and ``x__im``.
    Each complex output ``y`` is split into ``y__re`` and ``y__im``; real outputs
    retain their exact original output name.
    """
    real_map: dict[Node, Node] = {}
    complex_map: dict[Node, tuple[Node, Node]] = {}

    for node in program.live_nodes:
        op = node.op
        a = node.attrs
        if not node.spec.is_complex:
            if op == "real":
                real_map[node] = complex_map[node.inputs[0]][0]
                continue
            if op == "imag":
                real_map[node] = complex_map[node.inputs[0]][1]
                continue
            if op == "input":
                real_map[node] = node
                continue
            if op == "constant":
                real_map[node] = node
                continue
            rebuilt_inputs = tuple(real_map[inp] for inp in node.inputs)
            if rebuilt_inputs == node.inputs:
                real_map[node] = node
            else:
                real_map[node] = Node(op, rebuilt_inputs, node.spec, node.attributes)
            continue

        # Complex node -> (re_node, im_node) pair in real_dtype.
        if op == "input":
            name = a["name"]
            re_node = input_tensor(
                f"{name}__re", _real_spec(node.spec, imag_part=False)
            )
            im_node = input_tensor(f"{name}__im", _real_spec(node.spec, imag_part=True))
            complex_map[node] = (re_node, im_node)
        elif op == "constant":
            re_spec = _real_spec(node.spec, imag_part=False)
            im_spec = _real_spec(node.spec, imag_part=True)
            vals = tuple(Fraction(*pair) for pair in a["values"])
            re_node = constant(
                vals,
                indices=re_spec.indices,
                dtype=re_spec.dtype,
                symmetries=re_spec.symmetries,
                representation=re_spec.representation,
                structure=a.get("structure"),
            )
            im_node = constant(
                tuple(0 for _ in vals),
                indices=im_spec.indices,
                dtype=im_spec.dtype,
                symmetries=im_spec.symmetries,
                representation=im_spec.representation,
            )
            complex_map[node] = (re_node, im_node)
        elif op == "complex_compose":
            complex_map[node] = (real_map[node.inputs[0]], real_map[node.inputs[1]])
        elif op == "conjugate":
            re_in, im_in = complex_map[node.inputs[0]]
            complex_map[node] = (re_in, add(im_in, coefficients=(-1,)))
        elif op == "stop_gradient":
            re_in, im_in = complex_map[node.inputs[0]]
            complex_map[node] = (stop_gradient(re_in), stop_gradient(im_in))
        elif op == "cast":
            target_real = node.spec.real_dtype
            src = node.inputs[0]
            if src.spec.is_complex:
                re_in, im_in = complex_map[src]
                re_out = (
                    re_in
                    if re_in.spec.dtype == target_real
                    else cast(re_in, target_real)
                )
                im_out = (
                    im_in
                    if im_in.spec.dtype == target_real
                    else cast(im_in, target_real)
                )
            else:
                r = real_map[src]
                re_out = r if r.spec.dtype == target_real else cast(r, target_real)
                im_out = _zero_like(re_out)
            complex_map[node] = (re_out, im_out)
        elif op == "add":
            coeffs = tuple(Fraction(*pair) for pair in a["coefficients"])
            re_parts = [complex_map[inp][0] for inp in node.inputs]
            im_parts = [complex_map[inp][1] for inp in node.inputs]
            complex_map[node] = (
                add(*re_parts, coefficients=coeffs),
                add(*im_parts, coefficients=coeffs),
            )
        elif op == "multiply":
            ar, ai = complex_map[node.inputs[0]]
            br, bi = complex_map[node.inputs[1]]
            re_out = add(multiply(ar, br), multiply(ai, bi), coefficients=(1, -1))
            im_out = add(multiply(ar, bi), multiply(ai, br), coefficients=(1, 1))
            complex_map[node] = (re_out, im_out)
        elif op == "divide":
            ar, ai = complex_map[node.inputs[0]]
            br, bi = complex_map[node.inputs[1]]
            denom = add(multiply(br, br), multiply(bi, bi), coefficients=(1, 1))
            re_num = add(multiply(ar, br), multiply(ai, bi), coefficients=(1, 1))
            im_num = add(multiply(ai, br), multiply(ar, bi), coefficients=(1, -1))
            complex_map[node] = (divide(re_num, denom), divide(im_num, denom))
        elif op == "exp":
            ar, ai = complex_map[node.inputs[0]]
            mag = exp(ar)
            complex_map[node] = (multiply(mag, cos(ai)), multiply(mag, sin(ai)))
        elif op == "einsum":
            coeff = Fraction(*a["coefficient"])
            labels = a["labels"]
            out_labels = a["output"]
            real_out_spec = _real_spec(node.spec, imag_part=False)
            pairs = [complex_map[inp] for inp in node.inputs]
            re_terms: list[Node] = []
            re_coeffs: list[Fraction] = []
            im_terms: list[Node] = []
            im_coeffs: list[Fraction] = []
            for bits in itertools.product((0, 1), repeat=len(pairs)):
                n_im = sum(bits)
                sign = -1 if ((n_im // 2) % 2 == 1) else 1
                chosen = tuple(pairs[k][bit] for k, bit in enumerate(bits))
                term = Node(
                    "einsum",
                    chosen,
                    real_out_spec,
                    (
                        ("labels", labels),
                        ("output", out_labels),
                        ("coefficient", (1, 1)),
                    ),
                )
                if n_im % 2 == 0:
                    re_terms.append(term)
                    re_coeffs.append(coeff * sign)
                else:
                    im_terms.append(term)
                    im_coeffs.append(coeff * sign)
            re_out = add(*re_terms, coefficients=tuple(re_coeffs))
            im_out = (
                add(*im_terms, coefficients=tuple(im_coeffs))
                if im_terms
                else _zero_like(re_out)
            )
            complex_map[node] = (re_out, im_out)
        elif op == "transpose":
            re_in, im_in = complex_map[node.inputs[0]]
            complex_map[node] = (
                transpose(re_in, a["axes"]),
                transpose(im_in, a["axes"]),
            )
        elif op == "reshape":
            re_in, im_in = complex_map[node.inputs[0]]
            complex_map[node] = (
                reshape(re_in, node.spec.indices),
                reshape(im_in, node.spec.indices),
            )
        elif op == "slice":
            re_in, im_in = complex_map[node.inputs[0]]
            complex_map[node] = (
                slice_tensor(re_in, a["ranges"]),
                slice_tensor(im_in, a["ranges"]),
            )
        elif op == "gather":
            re_in, im_in = complex_map[node.inputs[0]]
            complex_map[node] = (
                gather(re_in, a["axis"], a["positions"]),
                gather(im_in, a["axis"], a["positions"]),
            )
        elif op == "indexed_gather":
            re_in, im_in = complex_map[node.inputs[0]]
            complex_map[node] = (
                indexed_gather(re_in, a["axis"], a["positions"]),
                indexed_gather(im_in, a["axis"], a["positions"]),
            )
        elif op == "scatter_add":
            re_in, im_in = complex_map[node.inputs[0]]
            target_idx = node.spec.indices[a["axis"]]
            complex_map[node] = (
                scatter_add(re_in, a["axis"], a["positions"], target_idx),
                scatter_add(im_in, a["axis"], a["positions"], target_idx),
            )
        elif op == "segment_sum":
            re_in, im_in = complex_map[node.inputs[0]]
            target_idx = node.spec.indices[a["axis"]]
            complex_map[node] = (
                segment_sum(re_in, a["axis"], a["offsets"], target_idx),
                segment_sum(im_in, a["axis"], a["offsets"], target_idx),
            )
        elif op == "reduce":
            re_in, im_in = complex_map[node.inputs[0]]
            complex_map[node] = (
                reduce_sum(re_in, a["axes"]),
                reduce_sum(im_in, a["axes"]),
            )
        elif op == "broadcast":
            re_in, im_in = complex_map[node.inputs[0]]
            complex_map[node] = (
                broadcast(re_in, node.spec.indices, a["axes"]),
                broadcast(im_in, node.spec.indices, a["axes"]),
            )
        elif op == "concat":
            re_parts = [complex_map[inp][0] for inp in node.inputs]
            im_parts = [complex_map[inp][1] for inp in node.inputs]
            complex_map[node] = (
                concat(*re_parts, axis=a["axis"]),
                concat(*im_parts, axis=a["axis"]),
            )
        else:
            raise ValueError(f"complex-to-real lowering does not support op {op!r}")

    lowered_outputs: dict[str, Node] = {}
    for out_name, out_node in program.outputs.items():
        if out_node.spec.is_complex:
            re_out, im_out = complex_map[out_node]
            lowered_outputs[f"{out_name}__re"] = re_out
            lowered_outputs[f"{out_name}__im"] = im_out
        else:
            lowered_outputs[out_name] = real_map[out_node]
    return Program(lowered_outputs)


def split_complex_feeds(
    program: Program, feeds: Mapping[str, typing.Any]
) -> dict[str, np.ndarray]:
    """Split complex feed tensors into ``name__re`` and ``name__im`` arrays for a real-lowered program."""
    out: dict[str, np.ndarray] = {}
    for node in program.live_nodes:
        if node.op != "input":
            continue
        name = node.attrs["name"]
        if name not in feeds:
            raise ValueError(f"missing tensor input: {name}")
        arr = np.asarray(feeds[name])
        if node.spec.is_complex:
            real_dt = np.dtype(node.spec.real_dtype)
            out[f"{name}__re"] = np.real(arr).astype(real_dt, copy=True)
            out[f"{name}__im"] = np.imag(arr).astype(real_dt, copy=True)
        else:
            out[name] = arr
    return out


def combine_complex_outputs(
    program: Program, real_outputs: Mapping[str, np.ndarray]
) -> dict[str, np.ndarray]:
    """Recombine ``name__re`` and ``name__im`` real-lowered outputs into complex arrays."""
    out: dict[str, np.ndarray] = {}
    for name, node in program.outputs.items():
        if node.spec.is_complex:
            out[name] = (
                real_outputs[f"{name}__re"] + 1j * real_outputs[f"{name}__im"]
            ).astype(node.spec.dtype, copy=False)
        else:
            out[name] = real_outputs[name]
    return out
