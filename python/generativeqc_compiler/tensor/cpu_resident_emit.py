"""Resident CPU and WebAssembly AOT emitter for planned TensorIR programs.

Reuses the pure-Python SSA planning output of
:func:`generativeqc_compiler.tensor.cuda_plan.plan_cuda` (lifetime-reused
aligned byte arena, view/elementwise fusion, direct and direct-swap GEMM
classification) to emit a portable C++17 translation unit targeting both
native CPUs and Emscripten WebAssembly (WASM32/WASM64 with optional Eigen
SIMD128 GEMMs).

Static constants, index tables, and optional persistent parameter inputs are
packed into an external binary blob (``weights.bin``) accompanied by a JSON
manifest recording its SHA-256 digest for external integrity checks (while the
runtime loader checks exact byte length), keeping compiled code and model
weights decoupled with zero heap allocations per evaluation step.
"""

from __future__ import annotations

import hashlib
import json
import re
import struct
import typing
from dataclasses import dataclass
from fractions import Fraction
from math import prod
from pathlib import Path

from .cuda_dtype import scalar_type
from .cuda_gemm import gemm_contract
from .cuda_plan import _index_table_values, strides
from .ir import BINARY_TRANSCENDENTALS, COMPARISONS, TRANSCENDENTALS
from .rational_power import emit_rational_power_statements
from .transpose_lowering import coalesce_transpose as _coalesce_transpose

_PREFIX_RE = re.compile(r"\A(?:[A-Za-z_][A-Za-z0-9_]*)?\Z")
_INT32_MAX = (1 << 31) - 1


@dataclass(frozen=True)
class CpuResidentBundle:
    """Self-contained AOT bundle: generated C++17 source, binary blob, and manifest."""

    cpp_source: str
    weights_blob: bytes
    manifest: dict[str, typing.Any]


def _ctype(dtype: str) -> str:
    if dtype == "int64":
        return "std::int64_t"
    if dtype == "bool":
        return "unsigned char"
    return scalar_type(dtype).ctype


def _literal(dtype: str, pair: tuple[int, int]) -> str:
    val = float(Fraction(*pair))
    if dtype == "float32":
        # Round explicitly to binary32 so literals match float32 semantics.
        f32 = struct.unpack("<f", struct.pack("<f", val))[0]
        return f"static_cast<float>({f32.hex()})"
    return val.hex()


def _zero(dtype: str) -> str:
    if dtype == "float32":
        return "0.0f"
    if dtype == "float64":
        return "0.0"
    if dtype == "int64":
        return "0LL"
    return "static_cast<unsigned char>(0)"


def _integer(value: int, *, use_i32: bool) -> str:
    return f"{int(value)}" if use_i32 else f"{int(value)}LL"


def _coordinate(
    linear: str, shape: tuple[int, ...], axis: int, *, use_i32: bool
) -> str:
    stride = max(1, prod(shape[axis + 1 :]))
    extent = max(1, shape[axis])
    s_lit = _integer(stride, use_i32=use_i32)
    e_lit = _integer(extent, use_i32=use_i32)
    if stride == 1:
        return f"(({linear}) % {e_lit})"
    return f"((({linear}) / {s_lit}) % {e_lit})"


def _flat(
    coordinates: typing.Sequence[str], shape: tuple[int, ...], *, use_i32: bool
) -> str:
    terms = []
    for coord, stride in zip(coordinates, strides(shape), strict=True):
        if stride == 1:
            terms.append(f"({coord})")
        else:
            terms.append(f"({coord}) * {_integer(stride, use_i32=use_i32)}")
    return " + ".join(terms) or _integer(0, use_i32=use_i32)


def _read(i: int, index: str) -> str:
    return f"read_{i}(p, {index}, error)"


def _accumulation_dtype(plan: typing.Any, i: int) -> str:
    node = plan.steps[i].node
    precision_map = getattr(plan, "precision_by_node", None)
    if precision_map is not None and node in precision_map:
        return str(precision_map[node].accumulation_dtype)
    return str(node.spec.dtype)


def _cast_expr(expr: str, source_dtype: str, target_dtype: str) -> str:
    if source_dtype == target_dtype:
        return expr
    return f"static_cast<{_ctype(target_dtype)}>({expr})"


def _pad8_ll(values: typing.Sequence[int]) -> str:
    padded = list(values) + [0] * (8 - len(values))
    return "{" + ", ".join(f"{int(v)}LL" for v in padded) + "}"


def _classify_tiled_perm_einsum(
    plan: typing.Any, i: int
) -> (
    tuple[
        tuple[int, ...],
        tuple[int, ...],
        tuple[int, ...],
        tuple[int, ...],
        dict[int, int],
    ]
    | None
):
    """Classify a materialized binary einsum eligible for 32x32x32 stack tiling."""
    step = plan.steps[i]
    node = step.node
    if node.op != "einsum" or len(step.inputs) != 2:
        return None
    if plan.steps[step.inputs[0]].virtual or plan.steps[step.inputs[1]].virtual:
        return None
    a_lbl = tuple(node.attrs["labels"][0])
    b_lbl = tuple(node.attrs["labels"][1])
    out_lbl = tuple(node.attrs["output"])
    if (
        len(set(a_lbl)) != len(a_lbl)
        or len(set(b_lbl)) != len(b_lbl)
        or len(set(out_lbl)) != len(out_lbl)
    ):
        return None
    domains: dict[int, int] = {}
    for child, labels in zip(node.inputs, node.attrs["labels"], strict=True):
        domains.update(zip(labels, child.spec.shape, strict=True))
    a_set, b_set, out_set = set(a_lbl), set(b_lbl), set(out_lbl)
    batch_set = a_set & b_set & out_set
    m_set = (a_set & out_set) - b_set
    n_set = (b_set & out_set) - a_set
    k_set = (a_set & b_set) - out_set
    if (a_set | b_set | out_set) != (batch_set | m_set | n_set | k_set) or not k_set:
        return None
    if len(batch_set) > 8 or len(m_set) > 8 or len(n_set) > 8 or len(k_set) > 8:
        return None
    batch_size = prod(domains[l] for l in batch_set)
    m_size = prod(domains[l] for l in m_set)
    n_size = prod(domains[l] for l in n_set)
    k_size = prod(domains[l] for l in k_set)
    if batch_size <= 0 or m_size < 2 or n_size < 2 or k_size <= 0:
        return None
    if not (
        (m_size * n_size >= 16 and k_size >= 4) or (m_size * n_size * k_size >= 256)
    ):
        return None
    batch_ord = tuple(l for l in out_lbl if l in batch_set)
    m_ord = tuple(l for l in out_lbl if l in m_set)
    n_ord = tuple(l for l in out_lbl if l in n_set)
    k_ord = tuple(sorted(k_set))
    return (batch_ord, m_ord, n_ord, k_ord, domains)


def _hoisted_einsum_body(plan: typing.Any, i: int, *, use_i32: bool) -> str:
    """Emit a host-C++17 einsum body with hoisted output offsets and division-free reduction loops."""
    step = plan.steps[i]
    node = step.node
    dtype = node.spec.dtype
    if node.spec.size == 0:
        return f"return {_zero(dtype)};"
    acc_dtype = _accumulation_dtype(plan, i)
    acc_ty = _ctype(acc_dtype)
    domains: dict[str, int] = {}
    for child, labels in zip(node.inputs, node.attrs["labels"], strict=True):
        domains.update(zip(labels, child.spec.shape, strict=True))
    out_lbls = tuple(node.attrs["output"])
    reduced = tuple(label for label in sorted(domains) if label not in out_lbls)
    red_size = int(prod(domains[label] for label in reduced))
    coeff = _literal(dtype, node.attrs["coefficient"])
    if red_size == 0:
        narrowed0 = _cast_expr(_zero(acc_dtype), acc_dtype, dtype)
        num0, den0 = node.attrs["coefficient"]
        if num0 == den0:
            res0 = narrowed0
        elif num0 == -den0:
            res0 = f"(-({narrowed0}))"
        else:
            res0 = f"({narrowed0} * {coeff})"
        return f"return check_finite({res0}, error, {i});"
    out_shape = node.spec.shape
    lines: list[str] = []
    coord_vars: dict[str, str] = {}
    if len(out_lbls) == 1:
        coord_vars[out_lbls[0]] = "z"
    elif out_lbls:
        lines.append("I rem_z = z;")
        for ax in range(len(out_lbls) - 1, 0, -1):
            dim_lit = _integer(out_shape[ax], use_i32=use_i32)
            lines.append(f"const I qz_{ax} = rem_z / {dim_lit};")
            lines.append(f"const I oz_{ax} = rem_z - qz_{ax} * {dim_lit};")
            lines.append(f"rem_z = qz_{ax};")
            coord_vars[out_lbls[ax]] = f"oz_{ax}"
        lines.append("const I oz_0 = rem_z;")
        coord_vars[out_lbls[0]] = "oz_0"

    op_label_strides: list[dict[str, int]] = []
    op_bases: list[str] = []
    for op_idx, (child_step, labels) in enumerate(
        zip(step.inputs, node.attrs["labels"], strict=True)
    ):
        st = strides(plan.steps[child_step].node.spec.shape)
        lmap: dict[str, int] = {}
        for ax, lbl in enumerate(labels):
            lmap[lbl] = lmap.get(lbl, 0) + st[ax]
        op_label_strides.append(lmap)
        base_terms = []
        for lbl in out_lbls:
            s = lmap.get(lbl, 0)
            if s == 1:
                base_terms.append(coord_vars[lbl])
            elif s > 1:
                base_terms.append(f"{coord_vars[lbl]} * {_integer(s, use_i32=use_i32)}")
        if base_terms:
            lines.append(f"const I ob_{op_idx} = {' + '.join(base_terms)};")
            op_bases.append(f"ob_{op_idx}")
        else:
            op_bases.append(_integer(0, use_i32=use_i32))

    lines.append(f"{acc_ty} value = {_zero(acc_dtype)};")
    if red_size > 0:
        cur_offs = list(op_bases)

        def _emit_red(level: int, indent: str) -> None:
            if level == len(reduced):
                vals = [
                    _read(child_step, cur_offs[op_idx])
                    for op_idx, child_step in enumerate(step.inputs)
                ]
                term = vals[0]
                for val in vals[1:]:
                    term = f"({term} * {val})"
                contrib = _cast_expr(term, dtype, acc_dtype)
                lines.append(f"{indent}value = value + ({contrib});")
                return
            lbl = reduced[level]
            rvar = f"r_{level}"
            dim_lit = _integer(domains[lbl], use_i32=use_i32)
            lines.append(f"{indent}for (I {rvar} = 0; {rvar} < {dim_lit}; ++{rvar}) {{")
            saved = list(cur_offs)
            inner = indent + "    "
            for op_idx in range(len(step.inputs)):
                s = op_label_strides[op_idx].get(lbl, 0)
                if s != 0:
                    term = (
                        rvar if s == 1 else f"{rvar} * {_integer(s, use_i32=use_i32)}"
                    )
                    expr = (
                        term
                        if cur_offs[op_idx] in ("0", "0LL")
                        else f"{cur_offs[op_idx]} + {term}"
                    )
                    if level + 1 < len(reduced):
                        v = f"ro_{op_idx}_{level}"
                        lines.append(f"{inner}const I {v} = {expr};")
                        cur_offs[op_idx] = v
                    else:
                        cur_offs[op_idx] = expr
            _emit_red(level + 1, inner)
            cur_offs[:] = saved
            lines.append(f"{indent}}}")

        _emit_red(0, "")

    coeff = _literal(dtype, node.attrs["coefficient"])
    narrowed = _cast_expr(f"check_finite(value, error, {i})", acc_dtype, dtype)
    num, den = node.attrs["coefficient"]
    if num == den:
        result_expr = narrowed
    elif num == -den:
        result_expr = f"(-({narrowed}))"
    else:
        result_expr = f"({narrowed} * {coeff})"
    lines.append(f"return check_finite({result_expr}, error, {i});")
    return "\n".join(lines)


def _hoisted_reduce_body(plan: typing.Any, i: int, *, use_i32: bool) -> str:
    """Emit a host-C++17 reduce body with hoisted kept offsets and division-free reduction loops."""
    step = plan.steps[i]
    node = step.node
    child = step.inputs[0]
    dtype = node.spec.dtype
    if node.spec.size == 0:
        return f"return {_zero(dtype)};"
    acc_dtype = _accumulation_dtype(plan, i)
    acc_ty = _ctype(acc_dtype)
    src_shape = plan.steps[child].node.spec.shape
    src_strides = strides(src_shape)
    red_axes = tuple(node.attrs["axes"])
    red_size = int(prod(src_shape[ax] for ax in red_axes))
    if red_size == 0:
        return f"return {_zero(dtype)};"
    red_set = set(red_axes)
    kept_axes = tuple(ax for ax in range(len(src_shape)) if ax not in red_set)
    out_shape = node.spec.shape
    lines: list[str] = []
    base_terms: list[str] = []
    if len(kept_axes) == 1:
        s = src_strides[kept_axes[0]]
        base_terms.append("z" if s == 1 else f"z * {_integer(s, use_i32=use_i32)}")
    elif kept_axes:
        lines.append("I rem_z = z;")
        coords = [""] * len(kept_axes)
        for k_idx in range(len(kept_axes) - 1, 0, -1):
            dim_lit = _integer(out_shape[k_idx], use_i32=use_i32)
            lines.append(f"const I qz_{k_idx} = rem_z / {dim_lit};")
            lines.append(f"const I oz_{k_idx} = rem_z - qz_{k_idx} * {dim_lit};")
            lines.append(f"rem_z = qz_{k_idx};")
            coords[k_idx] = f"oz_{k_idx}"
        lines.append("const I oz_0 = rem_z;")
        coords[0] = "oz_0"
        for k_idx, src_ax in enumerate(kept_axes):
            s = src_strides[src_ax]
            base_terms.append(
                coords[k_idx]
                if s == 1
                else f"{coords[k_idx]} * {_integer(s, use_i32=use_i32)}"
            )
    if base_terms:
        lines.append(f"const I src_base = {' + '.join(base_terms)};")
        cur_off = "src_base"
    else:
        cur_off = _integer(0, use_i32=use_i32)

    lines.append(f"{acc_ty} value = {_zero(acc_dtype)};")
    if red_size > 0:

        def _emit_r(level: int, off_expr: str, indent: str) -> None:
            if level == len(red_axes):
                contrib = _cast_expr(_read(child, off_expr), dtype, acc_dtype)
                lines.append(f"{indent}value = value + ({contrib});")
                return
            src_ax = red_axes[level]
            rvar = f"r_{level}"
            dim_lit = _integer(src_shape[src_ax], use_i32=use_i32)
            s = src_strides[src_ax]
            lines.append(f"{indent}for (I {rvar} = 0; {rvar} < {dim_lit}; ++{rvar}) {{")
            term = rvar if s == 1 else f"{rvar} * {_integer(s, use_i32=use_i32)}"
            next_expr = term if off_expr in ("0", "0LL") else f"{off_expr} + {term}"
            inner = indent + "    "
            if level + 1 < len(red_axes):
                v = f"ro_{level}"
                lines.append(f"{inner}const I {v} = {next_expr};")
                _emit_r(level + 1, v, inner)
            else:
                _emit_r(level + 1, next_expr, inner)
            lines.append(f"{indent}}}")

        _emit_r(0, cur_off, "")

    result_expr = _cast_expr("value", acc_dtype, dtype)
    lines.append(f"return check_finite({result_expr}, error, {i});")
    return "\n".join(lines)


def _can_use_i32(plan: typing.Any) -> bool:
    """Return True when every tensor element/reduction/table count fits safely in signed int32."""
    for step in plan.steps:
        node = step.node
        if node.spec.size > _INT32_MAX:
            return False
        if any(dim > _INT32_MAX for dim in node.spec.shape):
            return False
        if node.op == "reduce":
            red = prod(node.inputs[0].spec.shape[ax] for ax in node.attrs["axes"])
            if red > _INT32_MAX:
                return False
        if node.op == "einsum":
            domains: dict[str, int] = {}
            for child, labels in zip(node.inputs, node.attrs["labels"], strict=True):
                domains.update(zip(labels, child.spec.shape, strict=True))
            red = prod(
                size
                for label, size in domains.items()
                if label not in node.attrs["output"]
            )
            if red > _INT32_MAX:
                return False
        if node.op == "scatter_add":
            target_extent = node.spec.shape[node.attrs["axis"]]
            src_extent = node.inputs[0].spec.shape[node.attrs["axis"]]
            if target_extent + 1 + src_extent > _INT32_MAX:
                return False
    return True


def _concat_body(plan: typing.Any, step: typing.Any, *, use_i32: bool) -> str:
    node = step.node
    if not node.spec.size:
        return f"return {_zero(node.spec.dtype)};"
    shape, axis = node.spec.shape, node.attrs["axis"]
    inner = prod(shape[axis + 1 :])
    row_width = shape[axis] * inner
    spans = []
    offset = 0
    for child, operand in zip(step.inputs, node.inputs, strict=True):
        width = operand.spec.shape[axis] * inner
        if width:
            spans.append((offset, width, child))
        offset += width

    def emit(begin: int, end: int) -> str:
        if end - begin == 1:
            start, width, child = spans[begin]
            idx = (
                f"row * {_integer(width, use_i32=use_i32)}"
                f" + column - {_integer(start, use_i32=use_i32)}"
            )
            return f"return {_read(child, idx)};"
        mid = (begin + end) // 2
        return (
            f"if (column < {_integer(spans[mid][0], use_i32=use_i32)}) {{\n"
            f"{emit(begin, mid)}\n}}"
            f" else {{\n{emit(mid, end)}\n}}"
        )

    rw_lit = _integer(row_width, use_i32=use_i32)
    return f"const I row = z / {rw_lit};\nconst I column = z % {rw_lit};\n{emit(0, len(spans))}"


def _eval_body(plan: typing.Any, i: int, *, use_i32: bool) -> str:
    step = plan.steps[i]
    node, a, args = step.node, step.node.attrs, step.inputs
    dtype = node.spec.dtype
    ty = _ctype(dtype)
    shape = node.spec.shape
    c = [_coordinate("z", shape, axis, use_i32=use_i32) for axis in range(len(shape))]

    if node.op == "concat":
        return _concat_body(plan, step, use_i32=use_i32)
    if node.op in COMPARISONS:
        op_ty = _ctype(plan.steps[args[0]].node.spec.dtype)
        op_sym = {
            "equal": "==",
            "not_equal": "!=",
            "greater": ">",
            "greater_equal": ">=",
            "less": "<",
            "less_equal": "<=",
        }[node.op]
        return (
            f"const {op_ty} lhs = {_read(args[0], 'z')};\n"
            f"const {op_ty} rhs = {_read(args[1], 'z')};\n"
            f"return static_cast<unsigned char>(lhs {op_sym} rhs);"
        )
    if node.op == "logical_not":
        return f"return static_cast<unsigned char>(!({_read(args[0], 'z')} != 0));"
    if node.op in ("logical_and", "logical_or"):
        op_sym = "&&" if node.op == "logical_and" else "||"
        return (
            f"const unsigned char lhs = {_read(args[0], 'z')};\n"
            f"const unsigned char rhs = {_read(args[1], 'z')};\n"
            f"return static_cast<unsigned char>((lhs != 0) {op_sym} (rhs != 0));"
        )
    if node.op == "where":
        # Evaluate both branches eagerly so domain/finite diagnostics match TensorIR semantics.
        return (
            f"const unsigned char cond = {_read(args[0], 'z')};\n"
            f"const {ty} left = {_read(args[1], 'z')};\n"
            f"const {ty} right = {_read(args[2], 'z')};\n"
            "return cond ? left : right;"
        )
    if node.op == "stop_gradient":
        return f"return {_read(args[0], 'z')};"
    if node.op in (
        "reshape",
        "transpose",
        "slice",
        "broadcast",
        "gather",
        "indexed_gather",
    ):
        child = args[0]
        src_shape = plan.steps[child].node.spec.shape
        if node.op == "reshape":
            index = "z"
        elif node.op == "transpose":
            src = [c[a["axes"].index(axis)] for axis in range(len(src_shape))]
            index = _flat(src, src_shape, use_i32=use_i32)
        elif node.op == "slice":
            index = _flat(
                [
                    f"({coord} + {_integer(start, use_i32=use_i32)})"
                    for coord, (start, _) in zip(c, a["ranges"], strict=True)
                ],
                src_shape,
                use_i32=use_i32,
            )
        elif node.op == "broadcast":
            index = _flat([c[axis] for axis in a["axes"]], src_shape, use_i32=use_i32)
        else:
            table = dict(plan.index_tables)[i]
            c[a["axis"]] = (
                f"static_cast<I>(load_elem<std::int64_t>(p, {table}ULL, static_cast<std::size_t>({c[a['axis']]})))"
            )
            index = _flat(c, src_shape, use_i32=use_i32)
        return f"return {_read(child, index)};"
    if node.op == "cast":
        child = args[0]
        return (
            f"return check_finite(static_cast<{ty}>({_read(child, 'z')}), error, {i});"
        )
    if node.op == "add":
        terms = []
        for child, factor in zip(args, a["coefficients"], strict=True):
            num, den = factor
            val_expr = _read(child, "z")
            if num == den:
                terms.append(val_expr)
            elif num == -den:
                terms.append(f"(-({val_expr}))")
            else:
                terms.append(f"({_literal(dtype, factor)} * {val_expr})")
        # Accumulate from +0.0 to preserve IEEE-754 signed-zero parity with the
        # reference interpreter (e.g. add(-0.0, -0.0) -> +0.0, add(+0.0, (-1,)) -> +0.0).
        lines = [f"{ty} value = {_zero(dtype)};"]
        for term in terms:
            lines.append(f"value = value + {term};")
        lines.append(f"return check_finite(value, error, {i});")
        return "\n".join(lines)
    if node.op == "multiply":
        return f"return check_finite({_read(args[0], 'z')} * {_read(args[1], 'z')}, error, {i});"
    if node.op == "divide":
        return f"return safe_quotient({_read(args[0], 'z')}, {_read(args[1], 'z')}, error, {i});"
    if node.op == "scaled_bilinear":
        ops = ", ".join(_read(ch, "z") for ch in args)
        return f"return scaled_bilinear({ops}, error, {i});"
    if node.op in TRANSCENDENTALS:
        lines = [f"const {ty} x = {_read(args[0], 'z')};"]
        if node.op in ("log", "power", "sqrt"):
            pred = (
                f"x >= static_cast<{ty}>(0)"
                if node.op == "sqrt"
                else f"x > static_cast<{ty}>(0)"
            )
            lines.append(
                f"if (!({pred})) {{ if (*error == 0) *error = -{len(plan.steps) + i + 1}; return {_zero(dtype)}; }}"
            )
        if node.op == "power":
            lowered = emit_rational_power_statements(
                "x",
                a["exponent"],
                ctype=ty,
                one_literal=_literal(dtype, (1, 1)),
                mul=lambda lhs, rhs: f"({lhs} * {rhs})",
                div=lambda lhs, rhs: f"({lhs} / {rhs})",
                sqrt=lambda arg: f"std::sqrt({arg})",
                cbrt=lambda arg: f"std::cbrt({arg})",
                prefix=f"pw_{i}",
            )
            if lowered is not None:
                setup_lines, expr = lowered
                lines.extend(setup_lines)
                lines.append(
                    f"return check_finite(static_cast<{ty}>({expr}), error, {i});"
                )
                return "\n".join(lines)
        fn = "std::pow" if node.op == "power" else f"std::{node.op}"
        call_args = (
            f"x, {_literal(dtype, a['exponent'])}" if node.op == "power" else "x"
        )
        lines.append(
            f"return check_finite(static_cast<{ty}>({fn}({call_args})), error, {i});"
        )
        return "\n".join(lines)
    if node.op in BINARY_TRANSCENDENTALS:
        return (
            f"const {ty} y = {_read(args[0], 'z')};\n"
            f"const {ty} x = {_read(args[1], 'z')};\n"
            f"return check_finite(static_cast<{ty}>(std::{node.op}(y, x)), error, {i});"
        )
    if node.op == "einsum":
        return _hoisted_einsum_body(plan, i, use_i32=use_i32)
    if node.op == "runtime_indexed_select":
        child, maps = args[0], args[1:]
        src_shape = plan.steps[child].node.spec.shape
        domain = c[0]
        selected = {}
        lines = []
        err_code = -(2 * len(plan.steps) + i + 1)
        for ordinal, (axis, mapping) in enumerate(zip(a["axes"], maps, strict=True)):
            raw_var = f"raw_{ordinal}"
            var = f"ri_{ordinal}"
            lines.append(f"const std::int64_t {raw_var} = {_read(mapping, domain)};")
            lines.append(
                f"if ({raw_var} < 0LL || {raw_var} >= {int(src_shape[axis])}LL) "
                f"{{ if (*error == 0) *error = {err_code}; return {_zero(dtype)}; }}"
            )
            lines.append(f"const I {var} = static_cast<I>({raw_var});")
            selected[axis] = var
        coords = []
        out_ax = 1
        for axis in range(len(src_shape)):
            if axis in selected:
                coords.append(selected[axis])
            else:
                coords.append(c[out_ax])
                out_ax += 1
        lines.append(
            f"return {_read(child, _flat(coords, src_shape, use_i32=use_i32))};"
        )
        return "\n".join(lines)
    if node.op in ("runtime_cartesian_select", "runtime_cartesian_scatter_add"):
        child, maps = args[0], args[1:]
        src_shape = plan.steps[child].node.spec.shape
        select = node.op == "runtime_cartesian_select"
        coords = list(c)
        lines = [] if select else [f"{ty} value = {_zero(dtype)};"]
        err_code = -(2 * len(plan.steps) + i + 1)
        for ordinal, (axis, mapping) in enumerate(zip(a["axes"], maps, strict=True)):
            pos = c[axis] if select else f"rl_{ordinal}"
            if not select:
                lines.append(
                    f"for (I {pos} = 0; {pos} < {_integer(src_shape[axis], use_i32=use_i32)}; ++{pos}) {{"
                )
            raw_var = f"raw_{ordinal}"
            var = f"ri_{ordinal}"
            lines.append(f"const std::int64_t {raw_var} = {_read(mapping, pos)};")
            extent = src_shape[axis] if select else shape[axis]
            lines.append(
                f"if ({raw_var} < 0LL || {raw_var} >= {int(extent)}LL) "
                f"{{ if (*error == 0) *error = {err_code}; return {_zero(dtype)}; }}"
            )
            lines.append(f"const I {var} = static_cast<I>({raw_var});")
            coords[axis] = var if select else pos
            if not select:
                lines.append(f"if ({var} == {c[axis]}) {{")
        contrib = _read(child, _flat(coords, src_shape, use_i32=use_i32))
        if select:
            lines.append(f"return {contrib};")
        else:
            lines.append(f"value = value + {contrib};")
            lines.extend("}}" for _ in maps)
            lines.append(f"return check_finite(value, error, {i});")
        return "\n".join(lines)
    if node.op == "scatter_add":
        child = args[0]
        src_shape = plan.steps[child].node.spec.shape
        axis = a["axis"]
        if not src_shape[axis]:
            return f"return {_zero(dtype)};"
        positions = a["positions"]
        target = c[axis]
        if positions and positions == tuple(
            range(positions[0], positions[0] + len(positions))
        ):
            start, stop = positions[0], positions[0] + len(positions)
            src = list(c)
            src[axis] = f"(t - {_integer(start, use_i32=use_i32)})"
            return (
                f"const I t = {target};\n"
                f"if (t >= {_integer(start, use_i32=use_i32)} && t < {_integer(stop, use_i32=use_i32)}) {{\n"
                f"    return check_finite({_read(child, _flat(src, src_shape, use_i32=use_i32))}, error, {i});\n"
                "}\n"
                f"return {_zero(dtype)};"
            )
        table = dict(plan.index_tables)[i]
        target_extent = shape[axis]
        src = list(c)
        src[axis] = "r"
        return (
            f"{ty} value = {_zero(dtype)};\n"
            f"const std::int64_t t64 = static_cast<std::int64_t>({target});\n"
            f"const std::int64_t begin = load_elem<std::int64_t>(p, {table}ULL, static_cast<std::size_t>(t64));\n"
            f"const std::int64_t end = load_elem<std::int64_t>(p, {table}ULL, static_cast<std::size_t>(t64 + 1LL));\n"
            "for (std::int64_t q = begin; q < end; ++q) {\n"
            f"    const I r = static_cast<I>(load_elem<std::int64_t>(p, {table}ULL, static_cast<std::size_t>({int(target_extent) + 1}LL + q)));\n"
            f"    value = value + {_read(child, _flat(src, src_shape, use_i32=use_i32))};\n"
            "}\n"
            f"return check_finite(value, error, {i});"
        )
    if node.op == "segment_sum":
        child = args[0]
        src_shape = plan.steps[child].node.spec.shape
        table = dict(plan.index_tables)[i]
        axis = a["axis"]
        seg = c[axis]
        src = list(c)
        src[axis] = "r"
        return (
            f"{ty} value = {_zero(dtype)};\n"
            f"const std::int64_t s64 = static_cast<std::int64_t>({seg});\n"
            f"const I begin = static_cast<I>(load_elem<std::int64_t>(p, {table}ULL, static_cast<std::size_t>(s64)));\n"
            f"const I end = static_cast<I>(load_elem<std::int64_t>(p, {table}ULL, static_cast<std::size_t>(s64 + 1LL)));\n"
            "for (I r = begin; r < end; ++r)\n"
            f"    value = value + {_read(child, _flat(src, src_shape, use_i32=use_i32))};\n"
            f"return check_finite(value, error, {i});"
        )
    if node.op == "reduce":
        return _hoisted_reduce_body(plan, i, use_i32=use_i32)
    raise ValueError(f"unsupported CPU/WASM resident primitive: {node.op}")


def _emit_empty_map_validation_fn(
    plan: typing.Any, i: int, *, use_i32: bool
) -> str | None:
    """Emit a standalone bounds-check step when a runtime-indexed op has 0 output/source iterations."""
    step = plan.steps[i]
    node, a, args = step.node, step.node.attrs, step.inputs
    if node.op in ("runtime_indexed_select", "runtime_cartesian_select"):
        if node.spec.size != 0:
            return None
        maps = args[1:]
        extents = [plan.steps[args[0]].node.spec.shape[ax] for ax in a["axes"]]
    elif node.op == "runtime_cartesian_scatter_add":
        if node.spec.size != 0:
            return None
        maps = args[1:]
        extents = [node.spec.shape[ax] for ax in a["axes"]]
    elif node.op in ("runtime_indexed_scatter_add", "runtime_indexed_max"):
        is_max = node.op == "runtime_indexed_max"
        src_step = args[1] if is_max else args[0]
        if plan.steps[src_step].node.spec.size != 0:
            return None
        maps = args[2:] if is_max else args[1:]
        extents = [node.spec.shape[ax] for ax in a["axes"]]
    else:
        return None
    checks: list[str] = []
    err_code = -(2 * len(plan.steps) + i + 1)
    for ordinal, (mapping, extent) in enumerate(zip(maps, extents, strict=True)):
        map_size = plan.steps[mapping].node.spec.size
        if not map_size:
            continue
        size_lit = _integer(map_size, use_i32=use_i32)
        checks.append(
            f"    for (I d = 0; d < {size_lit}; ++d) {{\n"
            f"        const std::int64_t raw_{ordinal} = {_read(mapping, 'd')};\n"
            f"        if (raw_{ordinal} < 0LL || raw_{ordinal} >= {int(extent)}LL) "
            f"{{ if (*error == 0) *error = {err_code}; return; }}\n"
            "    }"
        )
    if not checks:
        return None
    return (
        f"static void validate_maps_{i}(const unsigned char* p, int* error) noexcept {{\n"
        f"{chr(10).join(checks)}\n"
        "}"
    )


def _emit_step_fn(plan: typing.Any, i: int, *, use_i32: bool) -> str:
    step = plan.steps[i]
    node, a, args = step.node, step.node.attrs, step.inputs
    dtype = node.spec.dtype
    ty = _ctype(dtype)

    # 1. Direct GEMM -> RowMajor Eigen SIMD (or portable scalar fallback)
    # Only use direct GEMM when accumulation dtype matches storage dtype.
    if step.gemm.startswith("direct-") and _accumulation_dtype(plan, i) == dtype:
        g = gemm_contract(node)
        if g is None:  # pragma: no cover - planner invariant
            raise ValueError("direct GEMM step missing GemmContract")
        alpha = _literal(dtype, a["coefficient"])
        if step.gemm.startswith("direct-swap-"):
            left_step, right_step = args[1], args[0]
            flags = step.gemm.removeprefix("direct-swap-")
            m_dim, n_dim, k_dim = g.n, g.m, g.k
        else:
            left_step, right_step = args[0], args[1]
            flags = step.gemm.removeprefix("direct-")
            m_dim, n_dim, k_dim = g.m, g.n, g.k
        ta = "true" if flags[0] == "T" else "false"
        tb = "true" if flags[1] == "T" else "false"
        off_a = plan.steps[left_step].offset
        off_b = plan.steps[right_step].offset
        off_c = step.offset
        return (
            f"static void step_{i}(unsigned char* p, int* error) noexcept {{\n"
            f"    gemm_rowmajor<{ty}, {ta}, {tb}>(\n"
            f"        p, {off_a}ULL, {off_b}ULL, {off_c}ULL,\n"
            f"        {g.batch}LL, {m_dim}LL, {n_dim}LL, {k_dim}LL, {alpha}, error, {i});\n"
            "}"
        )

    # 1b. Non-direct materialized binary einsum (permuted or mixed-precision
    # accumulation) -> zero-heap 32x32x32 stack-tiled contraction helper.
    if node.op == "einsum" and dtype in ("float32", "float64"):
        tperm = _classify_tiled_perm_einsum(plan, i)
        if tperm is not None:
            batch_ord, m_ord, n_ord, k_ord, domains = tperm
            lhs_step, rhs_step = args[0], args[1]
            a_st = dict(
                zip(
                    node.attrs["labels"][0],
                    strides(plan.steps[lhs_step].node.spec.shape),
                    strict=True,
                )
            )
            b_st = dict(
                zip(
                    node.attrs["labels"][1],
                    strides(plan.steps[rhs_step].node.spec.shape),
                    strict=True,
                )
            )
            c_st = dict(
                zip(node.attrs["output"], strides(node.spec.shape), strict=True)
            )
            b_dims = tuple(domains[l] for l in batch_ord)
            m_dims = tuple(domains[l] for l in m_ord)
            n_dims = tuple(domains[l] for l in n_ord)
            k_dims = tuple(domains[l] for l in k_ord)
            acc_ty = _ctype(_accumulation_dtype(plan, i))
            alpha = _literal(dtype, a["coefficient"])
            bg_init = (
                f"{{{len(b_dims)}, {_pad8_ll(b_dims)}, "
                f"{_pad8_ll([a_st[l] for l in batch_ord])}, "
                f"{_pad8_ll([b_st[l] for l in batch_ord])}, "
                f"{_pad8_ll([c_st[l] for l in batch_ord])}}}"
            )
            mg_init = (
                f"{{{len(m_dims)}, {_pad8_ll(m_dims)}, "
                f"{_pad8_ll([a_st[l] for l in m_ord])}, "
                f"{_pad8_ll([c_st[l] for l in m_ord])}}}"
            )
            ng_init = (
                f"{{{len(n_dims)}, {_pad8_ll(n_dims)}, "
                f"{_pad8_ll([b_st[l] for l in n_ord])}, "
                f"{_pad8_ll([c_st[l] for l in n_ord])}}}"
            )
            kg_init = (
                f"{{{len(k_dims)}, {_pad8_ll(k_dims)}, "
                f"{_pad8_ll([a_st[l] for l in k_ord])}, "
                f"{_pad8_ll([b_st[l] for l in k_ord])}}}"
            )
            return (
                f"static void step_{i}(unsigned char* p, int* error) noexcept {{\n"
                f"    static const ResidentBatchGroup bg = {bg_init};\n"
                f"    static const ResidentAxisGroup mg = {mg_init};\n"
                f"    static const ResidentAxisGroup ng = {ng_init};\n"
                f"    static const ResidentAxisGroup kg = {kg_init};\n"
                f"    tiled_perm_contraction<{ty}, {acc_ty}>(\n"
                f"        p, {plan.steps[lhs_step].offset}ULL, {plan.steps[rhs_step].offset}ULL, {step.offset}ULL,\n"
                f"        {prod(b_dims)}LL, bg, {prod(m_dims)}LL, mg, {prod(n_dims)}LL, ng, {prod(k_dims)}LL, kg,\n"
                f"        {alpha}, error, {i});\n"
                "}"
            )

    # 1c. Materialized transpose with materialized input -> coalesced memcpy or 32x32 tile.
    if node.op == "transpose" and not plan.steps[args[0]].virtual:
        src_off = plan.steps[args[0]].offset
        c_shape, c_axes = _coalesce_transpose(node.spec.shape, tuple(a["axes"]))
        elem_bytes = node.spec.itemsize
        if len(c_shape) <= 1 or c_axes == tuple(range(len(c_shape))):
            total_bytes = node.spec.size * elem_bytes
            return (
                f"static void step_{i}(unsigned char* p, int*) noexcept {{\n"
                f"    std::memcpy(p + {step.offset}ULL, p + {src_off}ULL, {total_bytes}ULL);\n"
                "}"
            )
        if (
            len(c_shape) == 2
            and c_axes == (1, 0)
            and c_shape[0] >= 16
            and c_shape[1] >= 16
        ):
            return (
                f"static void step_{i}(unsigned char* p, int*) noexcept {{\n"
                f"    tiled_transpose_2d<{ty}>(p, {src_off}ULL, {step.offset}ULL, 1LL, {c_shape[0]}LL, {c_shape[1]}LL);\n"
                "}"
            )
        if (
            len(c_shape) == 3
            and c_axes == (0, 2, 1)
            and c_shape[1] >= 16
            and c_shape[2] >= 16
        ):
            return (
                f"static void step_{i}(unsigned char* p, int*) noexcept {{\n"
                f"    tiled_transpose_2d<{ty}>(p, {src_off}ULL, {step.offset}ULL, {c_shape[0]}LL, {c_shape[1]}LL, {c_shape[2]}LL);\n"
                "}"
            )
        if len(c_shape) >= 2 and c_axes[-1] == len(c_shape) - 1:
            # Innermost axis is contiguous in both source and destination:
            # stream whole contiguous slabs via std::memcpy in division-free loops.
            inner_bytes = int(c_shape[-1]) * elem_bytes
            outer_rank = len(c_shape) - 1
            src_c_shape = [0] * len(c_shape)
            for out_ax, src_ax in enumerate(c_axes):
                src_c_shape[src_ax] = int(c_shape[out_ax])
            src_c_strides = strides(tuple(src_c_shape))
            dst_c_strides = strides(tuple(int(d) for d in c_shape))
            loop_lines: list[str] = [
                f"static void step_{i}(unsigned char* p, int*) noexcept {{"
            ]
            indent = "    "
            for ax in range(outer_rank):
                loop_lines.append(
                    f"{indent}for (std::size_t c{ax} = 0; c{ax} < {int(c_shape[ax])}ULL; ++c{ax}) {{"
                )
                indent += "    "
            src_terms = " + ".join(
                f"c{ax} * {int(src_c_strides[c_axes[ax]]) * elem_bytes}ULL"
                for ax in range(outer_rank)
            )
            dst_terms = " + ".join(
                f"c{ax} * {int(dst_c_strides[ax]) * elem_bytes}ULL"
                for ax in range(outer_rank)
            )
            loop_lines.append(
                f"{indent}std::memcpy(p + {step.offset}ULL + {dst_terms}, "
                f"p + {src_off}ULL + {src_terms}, {inner_bytes}ULL);"
            )
            for _ in range(outer_rank):
                indent = indent[:-4]
                loop_lines.append(f"{indent}}}")
            loop_lines.append("}")
            return "\n".join(loop_lines)

    # 1d. Materialized concat with all materialized inputs -> contiguous memcpy blocks.
    if node.op == "concat" and all(not plan.steps[ch].virtual for ch in args):
        shape, axis = node.spec.shape, a["axis"]
        outer = prod(shape[:axis])
        elem_bytes = node.spec.itemsize
        inner_bytes = prod(shape[axis + 1 :]) * elem_bytes
        row_bytes = shape[axis] * inner_bytes
        copy_lines: list[str] = []
        dst_off = int(step.offset)
        for ch_step, child_node in zip(args, node.inputs, strict=True):
            width_bytes = child_node.spec.shape[axis] * inner_bytes
            if width_bytes:
                src_off = int(plan.steps[ch_step].offset)
                if outer == 1:
                    copy_lines.append(
                        f"    std::memcpy(p + {dst_off}ULL, p + {src_off}ULL, {width_bytes}ULL);"
                    )
                else:
                    copy_lines += [
                        f"    for (std::size_t blk = 0; blk < {outer}ULL; ++blk) {{",
                        f"        std::memcpy(p + {dst_off}ULL + blk * {row_bytes}ULL, p + {src_off}ULL + blk * {width_bytes}ULL, {width_bytes}ULL);",
                        "    }",
                    ]
            dst_off += width_bytes
        return (
            f"static void step_{i}(unsigned char* p, int*) noexcept {{\n"
            f"    (void)p;\n"
            f"{chr(10).join(copy_lines)}\n"
            "}"
        )

    # 2. runtime_indexed_scatter_add / runtime_indexed_max
    if node.op in ("runtime_indexed_scatter_add", "runtime_indexed_max"):
        is_max = node.op == "runtime_indexed_max"
        src_step = args[1] if is_max else args[0]
        maps = args[2:] if is_max else args[1:]
        src_shape = plan.steps[src_step].node.spec.shape
        src_size = plan.steps[src_step].node.spec.size
        dst_shape = node.spec.shape
        dst_size = node.spec.size
        err_code = -(2 * len(plan.steps) + i + 1)
        dst_lit = _integer(dst_size, use_i32=use_i32)
        if is_max:
            init_code = (
                f"    for (I z = 0; z < {dst_lit}; ++z)\n"
                f"        store_elem<{ty}>(p, {step.offset}ULL, static_cast<std::size_t>(z), {_read(args[0], 'z')});"
            )
        elif dtype in ("float32", "float64", "int64", "bool"):
            init_code = (
                f"    std::memset(p + {step.offset}ULL, 0, {dst_size * node.spec.itemsize}ULL);"
                if dst_size
                else ""
            )
        else:
            init_code = (
                f"    for (I z = 0; z < {dst_lit}; ++z)\n"
                f"        store_elem<{ty}>(p, {step.offset}ULL, static_cast<std::size_t>(z), {_zero(dtype)});"
            )

        if not src_size:
            return (
                f"static void step_{i}(unsigned char* p, int* error) noexcept {{\n"
                "    (void)error;\n"
                f"{init_code}\n"
                f"    for (I z = 0; z < {dst_lit}; ++z) check_finite(load_elem<{ty}>(p, {step.offset}ULL, static_cast<std::size_t>(z)), error, {i});\n"
                "}"
            )

        # Hoist c0 as the outer loop so map loads and bounds checks run once
        # per scattered slice instead of on every inner element.
        d0 = int(src_shape[0])
        tail_shape = tuple(int(d) for d in src_shape[1:])
        inner_size = int(prod(tail_shape)) if tail_shape else 1
        dst_strides = strides(dst_shape)
        selected: dict[int, str] = {}
        map_lines: list[str] = []
        for ordinal, (axis, mapping) in enumerate(zip(a["axes"], maps, strict=True)):
            raw_var = f"raw_{ordinal}"
            var = f"ri_{ordinal}"
            map_lines.append(
                f"        const std::int64_t {raw_var} = {_read(mapping, 'c0')};"
            )
            map_lines.append(
                f"        if ({raw_var} < 0LL || {raw_var} >= {int(dst_shape[axis])}LL) "
                f"{{ if (*error == 0) *error = {err_code}; return; }}"
            )
            map_lines.append(f"        const I {var} = static_cast<I>({raw_var});")
            selected[axis] = var
        base_terms = [
            f"({var} * {_integer(dst_strides[axis], use_i32=use_i32)})"
            for axis, var in sorted(selected.items())
        ]
        dst_base_expr = (
            " + ".join(base_terms) if base_terms else _integer(0, use_i32=use_i32)
        )
        unselected_dst_axes = [ax for ax in range(len(dst_shape)) if ax not in selected]
        tail_contiguous = unselected_dst_axes == list(
            range(len(dst_shape) - len(tail_shape), len(dst_shape))
        )

        if is_max:

            def _update(dst_expr: str, val_expr: str, ind: str) -> str:
                return (
                    f"{ind}const {ty} cur = load_elem<{ty}>(p, {step.offset}ULL, static_cast<std::size_t>({dst_expr}));\n"
                    f"{ind}if ({val_expr} > cur) store_elem<{ty}>(p, {step.offset}ULL, static_cast<std::size_t>({dst_expr}), {val_expr});"
                )
        else:

            def _update(dst_expr: str, val_expr: str, ind: str) -> str:
                return (
                    f"{ind}const {ty} cur = load_elem<{ty}>(p, {step.offset}ULL, static_cast<std::size_t>({dst_expr}));\n"
                    f"{ind}store_elem<{ty}>(p, {step.offset}ULL, static_cast<std::size_t>({dst_expr}), cur + {val_expr});"
                )

        d0_lit = _integer(d0, use_i32=use_i32)
        scatter_lines = [
            f"    for (I c0 = 0; c0 < {d0_lit}; ++c0) {{",
            *map_lines,
            f"        const I dst_base = {dst_base_expr};",
        ]
        if not tail_shape:
            scatter_lines.append(f"        const {ty} val = {_read(src_step, 'c0')};")
            scatter_lines.append(_update("dst_base", "val", "        "))
        elif tail_contiguous:
            inner_lit = _integer(inner_size, use_i32=use_i32)
            scatter_lines.append(f"        const I src_base = c0 * {inner_lit};")
            scatter_lines.append(f"        for (I k = 0; k < {inner_lit}; ++k) {{")
            scatter_lines.append(
                f"            const {ty} val = {_read(src_step, 'src_base + k')};"
            )
            scatter_lines.append(_update("dst_base + k", "val", "            "))
            scatter_lines.append("        }")
        else:
            inner_lit = _integer(inner_size, use_i32=use_i32)
            scatter_lines.append(f"        I src_off = c0 * {inner_lit};")
            ind = "        "
            for t_idx, dim_val in enumerate(tail_shape):
                dim_lit = _integer(dim_val, use_i32=use_i32)
                scatter_lines.append(
                    f"{ind}for (I tc{t_idx} = 0; tc{t_idx} < {dim_lit}; ++tc{t_idx}) {{"
                )
                ind += "    "
            tail_terms = " + ".join(
                f"(tc{t_idx} * {_integer(dst_strides[dst_ax], use_i32=use_i32)})"
                for t_idx, dst_ax in enumerate(unselected_dst_axes)
            )
            scatter_lines.append(f"{ind}const I dst = dst_base + {tail_terms};")
            scatter_lines.append(
                f"{ind}const {ty} val = {_read(src_step, 'src_off++')};"
            )
            scatter_lines.append(_update("dst", "val", ind))
            for _ in tail_shape:
                ind = ind[:-4]
                scatter_lines.append(f"{ind}}}")
        scatter_lines.append("    }")
        return (
            f"static void step_{i}(unsigned char* p, int* error) noexcept {{\n"
            f"{init_code}\n"
            f"{chr(10).join(scatter_lines)}\n"
            f"    for (I z = 0; z < {dst_lit}; ++z) check_finite(load_elem<{ty}>(p, {step.offset}ULL, static_cast<std::size_t>(z)), error, {i});\n"
            "}"
        )

    # 3. General materialized loop
    body = _eval_body(plan, i, use_i32=use_i32)
    size_lit = _integer(node.spec.size, use_i32=use_i32)
    return (
        f"static inline {ty} eval_{i}(const unsigned char* p, I z, int* error) noexcept {{\n"
        "(void)p; (void)z; (void)error;\n"
        f"{body}\n"
        "}\n"
        f"static void step_{i}(unsigned char* p, int* error) noexcept {{\n"
        f"    for (I z = 0; z < {size_lit}; ++z) {{\n"
        f"        store_elem<{ty}>(p, {step.offset}ULL, static_cast<std::size_t>(z), eval_{i}(p, z, error));\n"
        "    }\n"
        "}"
    )


def _collect_static_records(plan: typing.Any) -> list[tuple[int, bytes]]:
    """Serialize constant nodes and index tables as (arena_offset, raw_bytes)."""
    tables = dict(plan.index_tables)
    records: list[tuple[int, bytes]] = []
    for step_index, step in enumerate(plan.steps):
        node = step.node
        if node.op == "constant" and node.spec.size:
            dt = node.spec.dtype
            vals = node.attrs["values"]
            if dt == "bool":
                raw = bytes(1 if v else 0 for v in vals)
            elif dt == "int64":
                raw = struct.pack(f"<{len(vals)}q", *(int(v) for v in vals))
            elif dt == "float32":
                raw = struct.pack(
                    f"<{len(vals)}f", *(float(Fraction(*pair)) for pair in vals)
                )
            else:
                raw = struct.pack(
                    f"<{len(vals)}d", *(float(Fraction(*pair)) for pair in vals)
                )
            records.append((int(step.offset), raw))
        table_vals = _index_table_values(node)
        if table_vals:
            raw = struct.pack(f"<{len(table_vals)}q", *(int(v) for v in table_vals))
            records.append((int(tables[step_index]), raw))
    return records


def emit_cpu_resident_source(
    plan: typing.Any,
    *,
    static_input_names: typing.Iterable[str] = (),
    weight_storage_dtype: str = "float32",
    prefix: str = "gqc_",
    extra_cpp: str = "",
    address_bits: int = 32,
) -> tuple[str, dict[str, typing.Any]]:
    """Emit portable C++17 / WASM resident source and static layout metadata.

    Parameters
    ----------
    plan
        A :class:`~generativeqc_compiler.tensor.cuda_plan.TensorPlan` produced
        by :func:`~generativeqc_compiler.tensor.cuda_plan.plan_cuda`.
    static_input_names
        Input tensor names that will be populated once via ``<prefix>model_load_weights``
        from an external binary blob rather than written on every run.
    weight_storage_dtype
        Wire storage precision for ``float32`` static weight inputs in ``weights.bin``:
        ``"float32"`` (exact copy, default) or ``"float16"`` (IEEE-754 binary16 on wire,
        expanded to ``float32`` in the arena at load time).
    prefix
        Symbol prefix for exported ``extern "C"`` ABI entry points (default ``"gqc_"``).
    extra_cpp
        Optional C++ bridge code appended to the translation unit (for example,
        domain-specific neighbor builders or iterative drivers).
    address_bits
        Target ``std::size_t`` width in bits (32 for ``wasm32``/portable default,
        or 64 for 64-bit native targets).
    """
    if not _PREFIX_RE.match(prefix):
        raise ValueError("CPU resident symbol prefix must be empty or a C identifier")
    if weight_storage_dtype not in ("float32", "float16"):
        raise ValueError("weight_storage_dtype must be 'float32' or 'float16'")
    if address_bits not in (32, 64):
        raise ValueError("address_bits must be 32 or 64")
    max_size_t = (1 << address_bits) - 1
    if int(plan.arena_bytes) > max_size_t:
        raise ValueError(
            f"plan arena_bytes ({plan.arena_bytes}) exceeds {address_bits}-bit std::size_t limit ({max_size_t})"
        )
    for step in plan.steps:
        if (
            not step.virtual
            and step.layout is not None
            and not step.layout.is_c_contiguous
        ):
            raise ValueError(
                "CPU resident emitter requires C-contiguous materialized layouts; plan with layouts=False"
            )
    for _, idx in plan.outputs:
        step = plan.steps[idx]
        if step.virtual or step.last_use != len(plan.steps):
            raise ValueError(
                "resident outputs must be materialized and pinned for the full plan lifetime"
            )
    for idx in plan.inputs:
        step = plan.steps[idx]
        if step.virtual or step.last_use != len(plan.steps):
            raise ValueError(
                "resident inputs must be pinned for the full plan lifetime"
            )

    static_names = frozenset(static_input_names)
    known_inputs = {plan.steps[idx].node.attrs["name"] for idx in plan.inputs}
    unknown = static_names - known_inputs
    if unknown:
        raise ValueError(f"unknown static input names: {sorted(unknown)}")

    use_i32 = _can_use_i32(plan)
    index_ctype = "std::int32_t" if use_i32 else "std::int64_t"

    # Compute exact blob layout (static records first, then persistent weight inputs).
    static_records = _collect_static_records(plan)
    blob_cursor = 0
    static_entries: list[dict[str, int]] = []
    for offset, raw in static_records:
        static_entries.append(
            {
                "arena_offset": offset,
                "blob_offset": blob_cursor,
                "nbytes": len(raw),
            }
        )
        blob_cursor += len(raw)

    weight_entries: list[dict[str, typing.Any]] = []
    dynamic_inputs: dict[str, dict[str, typing.Any]] = {}
    validation_calls: list[str] = []
    for slot, step_idx in enumerate(plan.inputs):
        step = plan.steps[step_idx]
        node = step.node
        name = node.attrs["name"]
        dtype = node.spec.dtype
        shape = list(node.spec.shape)
        nbytes = int(node.spec.size * node.spec.itemsize)
        if name in static_names:
            use_fp16 = weight_storage_dtype == "float16" and dtype == "float32"
            blob_nbytes = int(node.spec.size * 2) if use_fp16 else nbytes
            weight_entries.append(
                {
                    "name": name,
                    "slot": slot,
                    "arena_offset": int(step.offset),
                    "blob_offset": blob_cursor,
                    "nbytes": nbytes,
                    "blob_nbytes": blob_nbytes,
                    "dtype": dtype,
                    "storage_dtype": "float16" if use_fp16 else dtype,
                    "shape": shape,
                }
            )
            blob_cursor += blob_nbytes
        else:
            dynamic_inputs[name] = {
                "slot": slot,
                "arena_offset": int(step.offset),
                "nbytes": nbytes,
                "dtype": dtype,
                "shape": shape,
            }
            if node.spec.size:
                if dtype in ("float32", "float64"):
                    validation_calls.append(
                        f"validate_real_span<{_ctype(dtype)}>(p, {step.offset}ULL, {node.spec.size}ULL, &err, {step_idx});"
                    )
                elif dtype == "bool":
                    validation_calls.append(
                        f"validate_bool_span(p, {step.offset}ULL, {node.spec.size}ULL, &err, {step_idx});"
                    )

    if blob_cursor > max_size_t:
        raise ValueError(
            f"weights blob ({blob_cursor} bytes) exceeds {address_bits}-bit std::size_t limit ({max_size_t})"
        )

    outputs: dict[str, dict[str, typing.Any]] = {}
    for slot, (name, step_idx) in enumerate(plan.outputs):
        step = plan.steps[step_idx]
        node = step.node
        outputs[name] = {
            "slot": slot,
            "arena_offset": int(step.offset),
            "nbytes": int(node.spec.size * node.spec.itemsize),
            "dtype": node.spec.dtype,
            "shape": list(node.spec.shape),
        }

    ns = f"generativeqc_cpu_resident_{prefix or 'default'}"
    parts: list[str] = [
        f"""// Generated by GenerativeQC TensorIR Resident CPU/WASM AOT Emitter
#include "cpu_resident_runtime.hpp"

namespace {ns} {{
using namespace generativeqc_tensor_cpu_resident;
using I = {index_ctype};
"""
    ]

    emitted_steps: list[int] = []
    emitted_calls: list[str] = []
    for i, step in enumerate(plan.steps):
        node = step.node
        ty = _ctype(node.spec.dtype)
        if step.virtual:
            body = _eval_body(plan, i, use_i32=use_i32)
            parts.append(
                f"static inline {ty} read_{i}(const unsigned char* p, I z, int* error) noexcept {{\n"
                "(void)p; (void)z; (void)error;\n"
                f"{body}\n"
                "}\n"
            )
        else:
            parts.append(
                f"static inline {ty} read_{i}(const unsigned char* p, I z, int*) noexcept "
                f"{{ return load_elem<{ty}>(p, {step.offset}ULL, static_cast<std::size_t>(z)); }}\n"
            )
            if node.op not in ("input", "constant") and node.spec.size:
                parts.append(_emit_step_fn(plan, i, use_i32=use_i32) + "\n")
                emitted_steps.append(i)
                emitted_calls.append(f"step_{i}(p, &err); if (err) return err;")
        empty_map_fn = _emit_empty_map_validation_fn(plan, i, use_i32=use_i32)
        if empty_map_fn is not None:
            parts.append(empty_map_fn + "\n")
            emitted_calls.append(f"validate_maps_{i}(p, &err); if (err) return err;")

    all_copies = [
        {
            "arena_offset": e["arena_offset"],
            "blob_offset": e["blob_offset"],
            "blob_nbytes": e["nbytes"],
            "fp16_to_fp32": False,
        }
        for e in static_entries
    ] + [
        {
            "arena_offset": e["arena_offset"],
            "blob_offset": e["blob_offset"],
            "blob_nbytes": e["blob_nbytes"],
            "fp16_to_fp32": e["storage_dtype"] == "float16",
        }
        for e in weight_entries
    ]
    copy_rows = ",\n    ".join(
        f"{{{e['arena_offset']}ULL, {e['blob_offset']}ULL, {e['blob_nbytes']}ULL, {'true' if e['fp16_to_fp32'] else 'false'}}}"
        for e in all_copies
    )
    validate_block = "\n    ".join(
        f"{call} if (err) return err;" for call in validation_calls
    )
    step_calls = "\n    ".join(emitted_calls)
    needs_blob = bool(all_copies)

    parts.append(
        f"""
static_assert({plan.arena_bytes}ULL <= static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max()),
              "CPU resident arena_bytes exceeds target std::size_t capacity");
static_assert({blob_cursor}ULL <= static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max()),
              "CPU resident weights blob exceeds target std::size_t capacity");
static constexpr std::size_t kArenaBytes = static_cast<std::size_t>({plan.arena_bytes}ULL);
static constexpr std::size_t kWeightsBlobBytes = static_cast<std::size_t>({blob_cursor}ULL);
static constexpr std::size_t kBlobCopyCount = {len(all_copies)}ULL;
static const BlobCopyEx kBlobCopies[{max(1, len(all_copies))}] = {{
    {copy_rows if copy_rows else "{0ULL, 0ULL, 0ULL, false}"}
}};

static int run_plan(unsigned char* p) noexcept {{
    int err = 0;
    {validate_block}
    {step_calls}
    (void)p;
    return err;
}}

}}  // namespace {ns}

extern "C" {{

void* {prefix}model_create() {{
    auto* ctx = new generativeqc_tensor_cpu_resident::ResidentContext({ns}::kArenaBytes);
    {"ctx->weights_loaded = true;" if not needs_blob else ""}
    return ctx;
}}

void {prefix}model_destroy(void* ptr) {{
    delete static_cast<generativeqc_tensor_cpu_resident::ResidentContext*>(ptr);
}}

std::size_t {prefix}model_arena_bytes() {{
    return {ns}::kArenaBytes;
}}

std::size_t {prefix}model_weights_bytes() {{
    return {ns}::kWeightsBlobBytes;
}}

unsigned char* {prefix}model_arena_ptr(void* ptr) {{
    if (!ptr) return nullptr;
    return static_cast<generativeqc_tensor_cpu_resident::ResidentContext*>(ptr)->arena();
}}

int {prefix}model_load_weights(void* ptr, const unsigned char* blob, std::size_t nbytes) {{
    return generativeqc_tensor_cpu_resident::load_blob_ex(
        static_cast<generativeqc_tensor_cpu_resident::ResidentContext*>(ptr),
        blob, nbytes, {ns}::kWeightsBlobBytes, {ns}::kBlobCopies, {ns}::kBlobCopyCount);
}}

int {prefix}model_run(void* ptr) {{
    if (!ptr) return -1;
    auto* ctx = static_cast<generativeqc_tensor_cpu_resident::ResidentContext*>(ptr);
    if (!ctx->weights_loaded) return -2;
    ctx->last_error = {ns}::run_plan(ctx->arena());
    return ctx->last_error;
}}

}}  // extern "C"
{extra_cpp}
"""
    )

    manifest = {
        "format": "gqc-cpu-resident-v1",
        "prefix": prefix,
        "index_type": "int32" if use_i32 else "int64",
        "arena_bytes": int(plan.arena_bytes),
        "emitted_steps": len(emitted_steps),
        "gemm_steps": sum(
            1
            for i in emitted_steps
            if plan.steps[i].gemm.startswith("direct-")
            and _accumulation_dtype(plan, i) == plan.steps[i].node.spec.dtype
        ),
        "weights_bin": {
            "nbytes": blob_cursor,
            "n_static_records": len(static_entries),
            "n_weight_tensors": len(weight_entries),
            "n_parameters": int(sum(prod(e["shape"]) for e in weight_entries)),
            "weights": weight_entries,
        },
        "dynamic_inputs": dynamic_inputs,
        "outputs": outputs,
    }
    return "".join(parts), manifest


def pack_cpu_resident_bundle(
    plan: typing.Any,
    *,
    weight_feeds: typing.Mapping[str, typing.Any] | None = None,
    weight_storage_dtype: str = "float32",
    prefix: str = "gqc_",
    extra_cpp: str = "",
    out_dir: str | Path | None = None,
    address_bits: int = 32,
) -> CpuResidentBundle:
    """Emit C++17 source and pack static data + persistent weights into one blob + manifest."""
    import numpy as np

    weights = dict(weight_feeds or {})
    cpp_source, manifest = emit_cpu_resident_source(
        plan,
        static_input_names=weights.keys(),
        weight_storage_dtype=weight_storage_dtype,
        prefix=prefix,
        extra_cpp=extra_cpp,
        address_bits=address_bits,
    )

    blob_parts: list[bytes] = [raw for _, raw in _collect_static_records(plan)]
    for entry in manifest["weights_bin"]["weights"]:
        name = entry["name"]
        raw_input = weights[name]
        dtype = entry["dtype"]
        storage_dtype = entry["storage_dtype"]
        raw_arr = np.asarray(raw_input)
        if dtype == "int64" and raw_arr.dtype != np.dtype("int64"):
            raise ValueError(f"weight {name!r} must be an int64 array")
        arr = np.asarray(raw_arr, dtype=np.dtype(dtype))
        if list(arr.shape) != entry["shape"]:
            raise ValueError(
                f"weight {name!r} shape mismatch: expected {entry['shape']}, got {list(arr.shape)}"
            )
        if dtype in ("float32", "float64") and not np.all(np.isfinite(arr)):
            raise ValueError(f"weight {name!r} contains non-finite values")
        if storage_dtype == "float16":
            packed = np.asarray(arr, dtype=np.float16)
            if not np.all(np.isfinite(packed)):
                raise ValueError(
                    f"weight {name!r} overflows float16 representation; use weight_storage_dtype='float32'"
                )
            raw = packed.tobytes()
        else:
            raw = arr.tobytes()
        if len(raw) != entry["blob_nbytes"]:
            raise ValueError(
                f"weight {name!r} byte length mismatch: expected {entry['blob_nbytes']}, got {len(raw)}"
            )
        blob_parts.append(raw)

    weights_blob = b"".join(blob_parts)
    if len(weights_blob) != manifest["weights_bin"]["nbytes"]:
        raise AssertionError("packed weights blob byte count mismatch")
    manifest["weights_bin"]["sha256"] = hashlib.sha256(weights_blob).hexdigest()

    if out_dir is not None:
        target_dir = Path(out_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        (target_dir / "model.cpp").write_text(cpp_source, encoding="utf-8")
        (target_dir / "weights.bin").write_bytes(weights_blob)
        (target_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )

    return CpuResidentBundle(
        cpp_source=cpp_source,
        weights_blob=weights_blob,
        manifest=manifest,
    )
