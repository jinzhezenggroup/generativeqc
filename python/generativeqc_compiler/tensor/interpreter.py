"""Independent-node NumPy reference execution for development and debugging.

This is not a production execution plan. The conservative byte budget counts
logical retained arrays and returned copies, not NumPy's internal scratch or
Python object overhead. GPU planning and AD belong to subsequent issues.
"""

from __future__ import annotations

import typing
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from generativeqc_compiler.common.array_execution import current_execution

from .precision import describe_precision
from .program import Program
from .scaled_arithmetic import scaled_bilinear_value
from .types import checked_size

if typing.TYPE_CHECKING:
    from .ir import Node


@dataclass(frozen=True)
class Execution:
    """Detached outputs/debug snapshots; caller inputs are never modified."""

    outputs: dict[str, typing.Any]
    intermediates: dict[str, typing.Any]
    logical_retained_bytes: int
    backend: str = "numpy-cpu-interpreter"


def _coefficient(pair: typing.Any, dtype: typing.Any) -> typing.Any:
    # Fraction conversion avoids overflowing large integer numerator and
    # denominator separately when their ratio is small and representable.
    return np.dtype(dtype).type(float(Fraction(*pair)))


def _mixed_einsum(
    node: Node, operands: list[np.ndarray], accumulation_dtype: str
) -> np.ndarray:
    """Reference FP32 term arithmetic with an explicit wider serial accumulator."""
    a = node.attrs
    compute = np.dtype(node.spec.dtype).type
    accumulate = np.dtype(accumulation_dtype).type
    domains: dict[int, int] = {}
    for value, labels in zip(operands, a["labels"], strict=True):
        domains.update(zip(labels, value.shape, strict=True))
    reduced = tuple(label for label in sorted(domains) if label not in a["output"])
    output_shape = tuple(domains[label] for label in a["output"])
    reduction_shape = tuple(domains[label] for label in reduced)
    result = np.empty(output_shape, dtype=node.spec.dtype)
    coefficient = compute(_coefficient(a["coefficient"], node.spec.dtype))
    for output_index in np.ndindex(output_shape):
        coordinates = dict(zip(a["output"], output_index, strict=True))
        total = accumulate(0.0)
        for reduction_index in np.ndindex(reduction_shape):
            coordinates.update(zip(reduced, reduction_index, strict=True))
            term = compute(1.0)
            for value, labels in zip(operands, a["labels"], strict=True):
                index = tuple(coordinates[label] for label in labels)
                term = compute(term * compute(value[index]))
            total = accumulate(total + accumulate(term))
        result[output_index] = compute(compute(total) * coefficient)
    return result


def _evaluate(
    node: Node,
    operands: list[np.ndarray],
    feeds: Mapping,
    accumulation_dtype: str | None = None,
) -> np.ndarray:
    a, op = node.attrs, node.op
    accumulation_dtype = (
        node.spec.dtype if accumulation_dtype is None else accumulation_dtype
    )
    if op == "input":
        name = a["name"]
        if name not in feeds:
            raise ValueError(f"missing tensor input: {name}")
        value = np.asarray(feeds[name])
        if value.dtype != np.dtype(node.spec.dtype) or value.shape != node.spec.shape:
            label = (
                "real dtype" if node.spec.dtype in ("float32", "float64") else "dtype"
            )
            raise ValueError(
                f"input {name} must have {label} {node.spec.dtype} and shape {node.spec.shape}"
            )
        tolerance = 1e-11 if node.spec.dtype in ("float64", "complex128") else 1e-6
        for symmetry in node.spec.symmetries:
            if node.spec.dtype == "int64":
                raise ValueError("int64 TensorIR controls cannot declare symmetry")
            transformed = value.transpose(symmetry.permutation)
            if symmetry.conjugate:
                transformed = np.conj(transformed)
            if not np.allclose(
                value,
                symmetry.sign * transformed,
                atol=tolerance,
                rtol=10 * tolerance,
            ):
                raise ValueError(f"input {name} violates its declared symmetry")
        return value
    if op == "constant":
        if node.spec.dtype == "bool":
            return np.array(a["values"], dtype=np.bool_).reshape(node.spec.shape)
        return np.array(
            [_coefficient(v, node.spec.dtype) for v in a["values"]],
            dtype=node.spec.dtype,
        ).reshape(node.spec.shape)
    if op == "cast":
        return operands[0].astype(node.spec.dtype, copy=True)
    if op == "conjugate":
        return np.conj(operands[0])
    if op == "real":
        return np.real(operands[0]).astype(node.spec.dtype, copy=True)
    if op == "imag":
        return np.imag(operands[0]).astype(node.spec.dtype, copy=True)
    if op == "complex_compose":
        return (operands[0] + 1j * operands[1]).astype(node.spec.dtype, copy=False)
    if op == "stop_gradient":
        return operands[0].copy()
    if op == "where":
        return np.where(*operands)
    if op in ("equal", "not_equal", "greater", "greater_equal", "less", "less_equal"):
        return getattr(np, op)(operands[0], operands[1])
    if op in ("logical_and", "logical_or"):
        return getattr(np, op)(operands[0], operands[1])
    if op == "logical_not":
        return np.logical_not(operands[0])
    if op == "add":
        result = np.zeros(node.spec.shape, dtype=node.spec.dtype)
        for operand, coefficient in zip(operands, a["coefficients"], strict=True):
            result += _coefficient(coefficient, node.spec.dtype) * operand
        return result
    if op == "multiply":
        return operands[0] * operands[1]
    if op == "divide":
        if np.any(operands[1] == 0):
            raise ValueError("tensor division by zero")
        return operands[0] / operands[1]
    if op == "scaled_bilinear":
        return scaled_bilinear_value(*operands)
    if op in ("exp", "log", "sqrt", "power", "sin", "cos", "tanh"):
        value = operands[0]
        if op in ("log", "power") and np.any(value <= 0):
            raise ValueError(f"tensor {op} domain requires strictly positive input")
        if op == "sqrt" and np.any(value < 0):
            raise ValueError("tensor sqrt domain requires nonnegative input")
        if op == "power":
            return np.power(value, _coefficient(a["exponent"], node.spec.dtype))
        return {
            "exp": np.exp,
            "log": np.log,
            "sqrt": np.sqrt,
            "sin": np.sin,
            "cos": np.cos,
            "tanh": np.tanh,
        }[op](value)
    if op == "atan2":
        return np.arctan2(operands[0], operands[1])
    if op == "cubic_spline_1d":
        x_val, coeffs = operands
        dtype = np.dtype(node.spec.dtype)
        m_intervals = coeffs.shape[0]
        lower = float(Fraction(*a["lower"]))
        inv_step = float(Fraction(*a["inv_step"]))
        deriv = int(a["deriv"])
        u_raw = (x_val.astype(np.float64) - lower) * inv_step
        if deriv == 0:
            u = np.clip(u_raw, 0.0, float(m_intervals))
            idx = np.minimum(np.floor(u).astype(np.intp), m_intervals - 1)
            dt = (u - idx).astype(dtype)[..., None]
            c = coeffs[idx]  # (*lead, W, 4)
            a0, a1, a2, a3 = c[..., 0], c[..., 1], c[..., 2], c[..., 3]
            out = a0 + dt * (a1 + dt * (a2 + dt * a3))
        else:
            ib = (u_raw >= 0.0) & (u_raw < float(m_intervals))
            out = np.zeros((*x_val.shape, coeffs.shape[1]), dtype=dtype)
            if np.any(ib):
                u_ib = u_raw[ib]
                idx_ib = np.minimum(np.floor(u_ib).astype(np.intp), m_intervals - 1)
                dt_ib = (u_ib - idx_ib).astype(dtype)[..., None]
                c_ib = coeffs[idx_ib]
                a1, a2, a3 = c_ib[..., 1], c_ib[..., 2], c_ib[..., 3]
                inv_s = dtype.type(inv_step)
                if deriv == 1:
                    raw_d = (
                        a1
                        + dt_ib * (dtype.type(2.0) * a2 + dtype.type(3.0) * a3 * dt_ib)
                    ) * inv_s
                elif deriv == 2:
                    raw_d = (dtype.type(2.0) * a2 + dtype.type(6.0) * a3 * dt_ib) * (
                        inv_s * inv_s
                    )
                else:
                    raw_d = (dtype.type(6.0) * a3) * (inv_s * inv_s * inv_s)
                out[ib] = raw_d
        return np.asarray(out, dtype=dtype)
    if op == "einsum":
        if accumulation_dtype != node.spec.dtype:
            return _mixed_einsum(node, operands, accumulation_dtype)
        arguments = []
        for value, labels in zip(operands, a["labels"], strict=True):
            arguments.extend((value, list(labels)))
        # optimize=False keeps a deterministic direct reference contraction;
        # contraction-tree selection is a separate lowering concern.
        # Some NumPy einsum kernels read a zero-stride value even when the
        # reduction extent is zero. Preserve the empty contraction identity
        # without inspecting backing bytes outside the logical operands.
        result = (
            np.zeros(node.spec.shape, dtype=node.spec.dtype)
            if any(value.size == 0 for value in operands)
            else np.einsum(*arguments, list(a["output"]), optimize=False)
        )
        return result * _coefficient(a["coefficient"], node.spec.dtype)
    if op == "runtime_indexed_select":
        value, maps = operands[0], operands[1:]
        axes = tuple(a["axes"])
        result = np.empty(node.spec.shape, dtype=node.spec.dtype)
        for mapping, axis in zip(maps, axes, strict=True):
            if np.any(mapping < 0) or np.any(mapping >= value.shape[axis]):
                raise ValueError(
                    "runtime_indexed_select coordinate is outside its source axis"
                )
        selected = dict(zip(axes, maps, strict=True))
        for domain_coordinate in range(node.spec.shape[0]):
            source = tuple(
                int(selected[axis][domain_coordinate])
                if axis in selected
                else slice(None)
                for axis in range(value.ndim)
            )
            result[domain_coordinate] = value[source]
        return result
    if op == "runtime_indexed_scatter_add":
        value, maps = operands[0], operands[1:]
        axes = tuple(a["axes"])
        result = np.zeros(node.spec.shape, dtype=node.spec.dtype)
        for mapping, axis in zip(maps, axes, strict=True):
            if np.any(mapping < 0) or np.any(mapping >= result.shape[axis]):
                raise ValueError(
                    "runtime_indexed_scatter_add coordinate is outside its target axis"
                )
        selected = dict(zip(axes, maps, strict=True))
        for domain_coordinate in range(value.shape[0]):
            target = tuple(
                int(selected[axis][domain_coordinate])
                if axis in selected
                else slice(None)
                for axis in range(result.ndim)
            )
            result[target] += value[domain_coordinate]
        return result
    if op == "runtime_indexed_max":
        init, value, maps = operands[0], operands[1], operands[2:]
        axes = tuple(a["axes"])
        result = np.array(init, dtype=node.spec.dtype, copy=True)
        for mapping, axis in zip(maps, axes, strict=True):
            if np.any(mapping < 0) or np.any(mapping >= result.shape[axis]):
                raise ValueError(
                    "runtime_indexed_max coordinate is outside its target axis"
                )
        selected = dict(zip(axes, maps, strict=True))
        for domain_coordinate in range(value.shape[0]):
            target = tuple(
                int(selected[axis][domain_coordinate])
                if axis in selected
                else slice(None)
                for axis in range(result.ndim)
            )
            result[target] = np.maximum(result[target], value[domain_coordinate])
        return result
    if op in ("runtime_cartesian_select", "runtime_cartesian_scatter_add"):
        value, maps = operands[0], operands[1:]
        selected = dict(zip(a["axes"], maps, strict=True))
        target_shape = (
            value.shape if op == "runtime_cartesian_select" else node.spec.shape
        )
        for axis, mapping in selected.items():
            if np.any(mapping < 0) or np.any(mapping >= target_shape[axis]):
                raise ValueError(f"{op} coordinate is outside its target axis")
        if op == "runtime_cartesian_select":
            for axis, mapping in selected.items():
                value = np.take(value, mapping, axis=axis)
            return value
        result = np.zeros(node.spec.shape, dtype=node.spec.dtype)
        for coordinate in np.ndindex(value.shape):
            target = tuple(
                int(selected[axis][position]) if axis in selected else position
                for axis, position in enumerate(coordinate)
            )
            result[target] += value[coordinate]
        return result
    if op == "concat":
        return np.concatenate(operands, axis=a["axis"])
    value = operands[0]
    if op == "transpose":
        return value.transpose(a["axes"])
    if op == "reshape":
        return value.reshape(node.spec.shape, order="C")
    if op == "slice":
        return value[tuple(slice(start, stop) for start, stop in a["ranges"])]
    if op in ("gather", "indexed_gather"):
        return np.take(value, np.asarray(a["positions"], dtype=np.intp), axis=a["axis"])
    if op == "scatter_add":
        result = np.zeros(node.spec.shape, dtype=node.spec.dtype)
        np.add.at(
            np.moveaxis(result, a["axis"], 0),
            np.asarray(a["positions"], dtype=np.intp),
            np.moveaxis(value, a["axis"], 0),
        )
        return result
    if op == "segment_sum":
        result = np.zeros(node.spec.shape, dtype=node.spec.dtype)
        source = np.moveaxis(value, a["axis"], 0)
        target = np.moveaxis(result, a["axis"], 0)
        # Consecutive offset boundaries define one fewer reduction segments.
        for segment, (start, stop) in enumerate(
            zip(a["offsets"], a["offsets"][1:], strict=False)
        ):
            target[segment] = np.sum(source[start:stop], axis=0, dtype=node.spec.dtype)
        return result
    if op == "runtime_segment_sum":
        value, offsets = operands
        axis = a["axis"]
        result = np.zeros(node.spec.shape, dtype=node.spec.dtype)
        source = np.moveaxis(value, axis, 0)
        target = np.moveaxis(result, axis, 0)
        src_len = source.shape[0]
        num_segments = target.shape[0]
        for segment in range(num_segments):
            start = int(offsets[segment])
            stop = int(offsets[segment + 1])
            if start < 0 or stop < start or stop > src_len:
                raise ValueError(
                    f"runtime_segment_sum invalid offset interval [{start}, {stop}) for extent {src_len}"
                )
            if stop > start:
                target[segment] = np.sum(
                    source[start:stop], axis=0, dtype=node.spec.dtype
                )
        return result
    if op == "runtime_segment_broadcast":
        value, offsets = operands
        axis = a["axis"]
        result = np.zeros(node.spec.shape, dtype=node.spec.dtype)
        source = np.moveaxis(value, axis, 0)
        target = np.moveaxis(result, axis, 0)
        dst_len = target.shape[0]
        num_segments = source.shape[0]
        for segment in range(num_segments):
            start = int(offsets[segment])
            stop = int(offsets[segment + 1])
            if start < 0 or stop < start or stop > dst_len:
                raise ValueError(
                    f"runtime_segment_broadcast invalid offset interval [{start}, {stop}) for extent {dst_len}"
                )
            if stop > start:
                target[start:stop] = source[segment]
        return result
    if op == "grouped_einsum":
        lhs, rhs, offsets = operands
        labels = a["labels"]
        out_labels = list(a["output"])
        coeff = _coefficient(a["coefficient"], node.spec.dtype)
        num_groups = node.spec.shape[0]
        src_len = lhs.shape[0]
        result = np.zeros(node.spec.shape, dtype=node.spec.dtype)
        # Leading group-element axis is shared and summed across each segment.
        elem_label = max((lbl for row in labels for lbl in row), default=-1) + 1
        lhs_idx = [elem_label, *labels[0]]
        rhs_idx = [elem_label, *labels[1]]
        for group in range(num_groups):
            start = int(offsets[group])
            stop = int(offsets[group + 1])
            if start < 0 or stop < start or stop > src_len:
                raise ValueError(
                    f"grouped_einsum invalid offset interval [{start}, {stop}) for extent {src_len}"
                )
            if stop > start and lhs.size > 0 and rhs.size > 0:
                seg_val = np.einsum(
                    lhs[start:stop],
                    lhs_idx,
                    rhs[start:stop],
                    rhs_idx,
                    out_labels,
                    optimize=False,
                )
                result[group] = seg_val * coeff
        return result
    if op == "reduce":
        if accumulation_dtype == node.spec.dtype:
            return np.sum(value, axis=a["axes"], dtype=node.spec.dtype)
        # Match the generated CUDA reduction exactly: iterate reduced
        # coordinates in C order and widen each FP32 term before one serial
        # FP64 round-to-nearest addition. NumPy's pairwise sum is intentionally
        # avoided here because it is a different numerical program.
        axes = tuple(a["axes"])
        kept = tuple(axis for axis in range(value.ndim) if axis not in axes)
        output_shape = tuple(value.shape[axis] for axis in kept)
        reduction_shape = tuple(value.shape[axis] for axis in axes)
        result = np.empty(output_shape, dtype=node.spec.dtype)
        accumulate = np.dtype(accumulation_dtype).type
        compute = np.dtype(node.spec.dtype).type
        for output_index in np.ndindex(output_shape):
            coordinates = dict(zip(kept, output_index, strict=True))
            total = accumulate(0.0)
            for reduction_index in np.ndindex(reduction_shape):
                coordinates.update(zip(axes, reduction_index, strict=True))
                index = tuple(coordinates[axis] for axis in range(value.ndim))
                total = accumulate(total + accumulate(compute(value[index])))
            result[output_index] = compute(total)
        return result
    if op == "broadcast":
        # The map need not preserve input order: transpose before inserting
        # singleton storage axes so each population lands on its declared slot.
        order = tuple(sorted(range(value.ndim), key=lambda i: a["axes"][i]))
        shape = [1] * len(node.spec.indices)
        for i, axis in enumerate(a["axes"]):
            shape[axis] = value.shape[i]
        return np.broadcast_to(value.transpose(order).reshape(shape), node.spec.shape)
    raise ValueError(f"unsupported interpreter primitive: {op}")


def _run(
    program: Program,
    feeds: Mapping,
    *,
    debug: bool,
    max_bytes: int,
) -> tuple[dict[Node, np.ndarray], dict[str, np.ndarray], int]:
    """Shared single-pass evaluator used by execution and derivative rules."""
    if not isinstance(program, Program) or not isinstance(feeds, Mapping):
        raise TypeError("tensor evaluation requires a Program and input mapping")
    checked_size(max_bytes, "interpreter byte budget")
    nodes = program.live_nodes
    retained = sum(n.spec.size * n.spec.itemsize for n in nodes)
    retained += sum(n.spec.size * n.spec.itemsize for n in program.outputs.values())
    if debug:
        retained += sum(n.spec.size * n.spec.itemsize for n in nodes)
    if retained > max_bytes:
        raise ValueError("tensor interpreter logical retained-byte budget exceeded")
    values, snapshots = {}, {}
    names = program.debug_names
    precision = (
        {value.name: value for value in describe_precision(program).values}
        if program.provenance.get("precision_execution") is not None
        else None
    )
    with np.errstate(divide="raise", invalid="raise", over="raise"):
        for node in nodes:
            try:
                value = np.asarray(
                    _evaluate(
                        node,
                        [values[n] for n in node.inputs],
                        feeds,
                        (
                            None
                            if precision is None or names[node] not in precision
                            else precision[names[node]].accumulation_dtype
                        ),
                    )
                )
            except (FloatingPointError, OverflowError) as exc:
                raise ValueError(
                    f"non-finite arithmetic at {names[node]} ({node.op})"
                ) from exc
            if value.shape != node.spec.shape or value.dtype != np.dtype(
                node.spec.dtype
            ):
                raise ValueError(
                    f"interpreter result violates {node.op} shape/dtype contract"
                )
            if not np.isfinite(value).all():
                raise ValueError(f"non-finite tensor at {names[node]} ({node.op})")
            # A fresh ndarray header prevents setflags from changing the
            # caller's input or the writeability of another shared view.
            value = value.view()
            value.flags.writeable = False
            values[node] = value
            if debug:
                snapshots[names[node]] = value.copy()
    return values, snapshots, retained


def evaluate_nodes(
    program: Program,
    feeds: Mapping,
    *,
    max_bytes: int = 256 * 1024 * 1024,
) -> dict[Node, np.ndarray]:
    """Return one read-only primal value per live SSA node.

    This is the internal execution snapshot consumed by derivative rules.  It
    is deliberately not a public result object: callers must treat every array
    as immutable and must not retain it after the next evaluation, because
    values may be views into interpreter-owned storage.
    """
    values, _, _ = _run(program, feeds, debug=False, max_bytes=max_bytes)
    return values


def execute(
    program: Program,
    feeds: Mapping,
    *,
    debug: bool = False,
    max_bytes: int = 256 * 1024 * 1024,
    namespace: typing.Any | None = None,
) -> Execution:
    """Evaluate live nodes in order, checking shapes, dtypes, and finiteness.

    ``namespace`` selects a bounded Array API-style validation backend.  The
    default (and explicit ``numpy``) path retains the independent NumPy oracle.
    Alternate namespaces fail closed for primitives without a portable lowering.

    Noncontiguous/negative-stride input arrays and read-only views are legal.
    Feed dictionaries may contain unused inputs so original and optimized
    programs share a fixture. Returned arrays never alias each other, inputs,
    or interpreter views. Every output/debug entry is an independent snapshot.
    """
    execution = current_execution()
    if execution is not None and namespace is None:
        return execution.tensor(program, feeds, debug=debug, max_bytes=max_bytes)
    if namespace is not None and namespace is not np:
        from .namespace_interpreter import execute_namespace

        outputs, snapshots, retained, backend = execute_namespace(
            program, feeds, namespace, debug=debug, max_bytes=max_bytes
        )
        return Execution(outputs, snapshots, retained, backend)

    values, snapshots, retained = _run(program, feeds, debug=debug, max_bytes=max_bytes)
    return Execution(
        {name: values[node].copy() for name, node in program.outputs.items()},
        snapshots,
        retained,
    )
