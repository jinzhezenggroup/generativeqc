"""Real-split lowering pass from complex TensorIR to real float32/float64 TensorIR.

This pass lowers complex64/complex128 TensorIR nodes (including complex einsums,
conjugation, Hermitian Bloch contractions, and complex exponentials) into the
shared real TensorIR without duplicating real optimization, CPU, or CUDA backends.
"""

from __future__ import annotations

import itertools
import typing
from dataclasses import replace
from fractions import Fraction

if typing.TYPE_CHECKING:
    from collections.abc import Mapping

    import numpy as np

from .ir import (
    Node,
    _infer,
    add,
    atan2,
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
    sqrt,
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


MAX_COMPLEX_EINSUM_OPERANDS = 10


def _validate_split_names(
    names_and_complex: typing.Iterable[tuple[str, bool]], kind: str
) -> None:
    """Reject collisions between explicit names and generated ``__re``/``__im`` names.

    Repeated occurrences of the same logical input with matching real/complex
    kind are permitted (matching ``Program``'s logical input grouping).
    """
    logical: dict[str, bool] = {}
    for name, is_complex in names_and_complex:
        if name in logical:
            if logical[name] != is_complex:
                raise ValueError(
                    f"complex-to-real lowering {kind} kind mismatch on {name!r}"
                )
            continue
        logical[name] = is_complex
    seen: set[str] = set()
    for name, is_complex in logical.items():
        targets = (f"{name}__re", f"{name}__im") if is_complex else (name,)
        for target in targets:
            if target in seen:
                raise ValueError(
                    f"complex-to-real lowering {kind} name collision on {target!r}"
                )
            seen.add(target)


def lower_complex_to_real(program: Program) -> Program:
    """Lower a complex-valued TensorIR Program into an equivalent real-only Program.

    Each complex input ``x`` is split into two real inputs ``x__re`` and ``x__im``.
    Each complex output ``y`` is split into ``y__re`` and ``y__im``; real outputs
    retain their exact original output name.
    """
    has_complex = any(node.spec.is_complex for node in program.live_nodes)
    if (
        isinstance(program.provenance, dict)
        and "precision_execution" in program.provenance
        and has_complex
    ):
        raise ValueError(
            "lower_complex_to_real does not support precision_execution provenance "
            "on programs containing complex nodes"
        )
    _validate_split_names(
        (
            (node.attrs["name"], node.spec.is_complex)
            for node in program.live_nodes
            if node.op == "input"
        ),
        "input",
    )
    _validate_split_names(
        ((name, node.spec.is_complex) for name, node in program.outputs.items()),
        "output",
    )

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
                rebuilt_spec = _infer(op, rebuilt_inputs, a, node.spec)
                real_map[node] = Node(op, rebuilt_inputs, rebuilt_spec, node.attributes)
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
            re_node = constant(vals, re_spec, structure=a.get("structure"))
            im_node = constant(tuple(0 for _ in vals), im_spec)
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
            # Work with half_r = |b|/2 so |b| > dtype max (e.g. 1.5e308+1.5e308j) never
            # overflows, derive unit direction via br_h/half_r, bi_h/half_r (avoiding
            # sin(pi) cancellation near the negative real axis), and factor
            # |b| = q * r_rem with u4 = ur^4 + ui^4 in [0.5, 1.0]:
            #   q8_r = |b|^(1/8) = 2^(1/8) * half_r^(1/8)
            #   q    = q8_r / u4        (== 1 on axes at |b|=1, ~2 on diagonal at |b|~1)
            #   r_rem = (half_r / q8_r) * (2 * u4) = |b|^(7/8) * u4
            # This preserves smallest subnormals divided by 1/i, lifts subnormals
            # divided by tiny b, and keeps near-limit numerators finite with zero constants.
            theta = atan2(bi, br)
            c = cos(theta)
            s = sin(theta)
            br_h = add(br, coefficients=(Fraction(1, 2),))
            bi_h = add(bi, coefficients=(Fraction(1, 2),))
            half_r = add(multiply(br_h, c), multiply(bi_h, s), coefficients=(1, 1))
            ur = divide(br_h, half_r)
            ui = divide(bi_h, half_r)
            ur2 = multiply(ur, ur)
            ui2 = multiply(ui, ui)
            u4 = add(multiply(ur2, ur2), multiply(ui2, ui2), coefficients=(1, 1))
            q8_r = add(
                sqrt(sqrt(sqrt(half_r))),
                coefficients=(Fraction(2.0**0.125),),
            )
            q = divide(q8_r, u4)
            r_rem = multiply(divide(half_r, q8_r), add(u4, coefficients=(2,)))
            ar_s = divide(ar, q)
            ai_s = divide(ai, q)
            re_out = add(
                divide(multiply(ar_s, ur), r_rem),
                divide(multiply(ai_s, ui), r_rem),
                coefficients=(1, 1),
            )
            im_out = add(
                divide(multiply(ai_s, ur), r_rem),
                divide(multiply(ar_s, ui), r_rem),
                coefficients=(1, -1),
            )
            complex_map[node] = (re_out, im_out)
        elif op == "exp":
            ar, ai = complex_map[node.inputs[0]]
            # Split exp(ar) = exp(ar/2) * exp(ar/2) so representable results near
            # the real-exp overflow boundary (e.g. 710 + i*pi/4) stay finite.
            half_ar = add(ar, coefficients=(Fraction(1, 2),))
            half_mag = exp(half_ar)
            complex_map[node] = (
                multiply(half_mag, multiply(half_mag, cos(ai))),
                multiply(half_mag, multiply(half_mag, sin(ai))),
            )
        elif op == "einsum":
            coeff = Fraction(*a["coefficient"])
            labels = a["labels"]
            out_labels = a["output"]
            real_out_spec = _real_spec(node.spec, imag_part=False)
            pairs = [complex_map[inp] for inp in node.inputs]
            if len(pairs) > MAX_COMPLEX_EINSUM_OPERANDS:
                raise ValueError(
                    f"complex einsum lowering supports at most {MAX_COMPLEX_EINSUM_OPERANDS} "
                    f"operands (got {len(pairs)}); factor the contraction into smaller steps first"
                )
            re_terms: list[Node] = []
            re_coeffs: list[Fraction] = []
            im_terms: list[Node] = []
            im_coeffs: list[Fraction] = []
            for bits in itertools.product((0, 1), repeat=len(pairs)):
                n_im = sum(bits)
                sign = -1 if ((n_im // 2) % 2 == 1) else 1
                chosen = tuple(pairs[k][bit] for k, bit in enumerate(bits))
                term_spec = replace(
                    real_out_spec,
                    differentiable=any(inp.spec.differentiable for inp in chosen),
                )
                term = Node(
                    "einsum",
                    chosen,
                    term_spec,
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
            target_idx = node.spec.indices[a["axis"]]
            complex_map[node] = (
                indexed_gather(re_in, a["axis"], a["positions"], target_idx),
                indexed_gather(im_in, a["axis"], a["positions"], target_idx),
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
            re_parts = tuple(complex_map[inp][0] for inp in node.inputs)
            im_parts = tuple(complex_map[inp][1] for inp in node.inputs)
            target_idx = node.spec.indices[a["axis"]]
            complex_map[node] = (
                concat(re_parts, a["axis"], target_idx),
                concat(im_parts, a["axis"], target_idx),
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
    return Program(
        lowered_outputs,
        provenance=program.provenance if not has_complex else None,
    )


def split_complex_feeds(
    program: Program, feeds: Mapping[str, typing.Any]
) -> dict[str, np.ndarray]:
    """Split complex feed tensors into ``name__re`` and ``name__im`` arrays for a real-lowered program."""
    import numpy as np

    _validate_split_names(
        (
            (node.attrs["name"], node.spec.is_complex)
            for node in program.live_nodes
            if node.op == "input"
        ),
        "input",
    )
    out: dict[str, np.ndarray] = {}
    for node in program.live_nodes:
        if node.op != "input":
            continue
        name = node.attrs["name"]
        if name not in feeds:
            raise ValueError(f"missing tensor input: {name}")
        arr = np.asarray(feeds[name])
        if node.spec.is_complex:
            expected_dt = np.dtype(node.spec.dtype)
            if arr.dtype != expected_dt:
                raise ValueError(
                    f"tensor input {name!r} expects dtype {node.spec.dtype}, got {arr.dtype}"
                )
            if not np.isfinite(arr).all():
                raise ValueError(f"non-finite tensor input: {name}")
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
    _validate_split_names(
        ((name, node.spec.is_complex) for name, node in program.outputs.items()),
        "output",
    )
    out: dict[str, np.ndarray] = {}
    for name, node in program.outputs.items():
        if node.spec.is_complex:
            out[name] = (
                real_outputs[f"{name}__re"] + 1j * real_outputs[f"{name}__im"]
            ).astype(node.spec.dtype, copy=False)
        else:
            out[name] = real_outputs[name]
    return out
