"""Explicit bounded FP64/Boolean CPU lowering of ordinary TensorIR primitives.

This materializing correctness backend accepts the ordinary FP64 primitives
needed by generated stationary/response programs, including indexing/reordering,
ragged accumulation, division and the range-safe bilinear quotient. It never
dispatches on method or source names. Unsupported semantics fail at generation,
before any allocation or compilation.
"""

import ctypes as ct
import re
import typing
from collections.abc import Mapping
from fractions import Fraction
from math import isfinite, prod
from pathlib import Path

import numpy as np

from generativeqc_compiler.common import cpp_adapter
from generativeqc_compiler.common.arrays import immutable
from generativeqc_compiler.common.native_runtime import compile_runtime
from generativeqc_compiler.common.paths import asset_path
from generativeqc_compiler.common.provenance import canonical_hash
from generativeqc_compiler.common.source_cache import cache_source

from .batch_schedule import scatter_add_inverted_table
from .cuda_emit import _coordinate, _flat
from .ir import (
    BINARY_TRANSCENDENTALS,
    BOOLEAN_VIEWS,
    COMPARISONS,
    LOGICAL_OPS,
    TRANSCENDENTALS,
)
from .optimize import prepare_for_backend
from .program import Program
from .types import checked_size


def _literal(pair: typing.Any) -> typing.Any:
    value = float(Fraction(*pair))
    if not isfinite(value):
        raise ValueError("CPU coefficient is not finite FP64")
    return value.hex()


CPU_PRIMITIVES = (
    frozenset(
        {
            "input",
            "constant",
            "where",
            "stop_gradient",
            "add",
            "multiply",
            "divide",
            "scaled_bilinear",
            "einsum",
            "transpose",
            "reshape",
            "slice",
            "concat",
            "gather",
            "indexed_gather",
            "scatter_add",
            "segment_sum",
            "runtime_indexed_select",
            "runtime_indexed_scatter_add",
            "runtime_indexed_max",
            "reduce",
            "broadcast",
        }
    )
    | TRANSCENDENTALS
    | BINARY_TRANSCENDENTALS
    | COMPARISONS
    | LOGICAL_OPS
)


def _byte_layout(nodes: typing.Iterable[typing.Any]) -> tuple[list[int], int]:
    """Align FP64 fields and retain one byte per Boolean, including empty fields."""
    offsets, cursor = [], 0
    for node in nodes:
        alignment = node.spec.itemsize
        cursor = (cursor + alignment - 1) // alignment * alignment
        offsets.append(cursor)
        cursor += node.spec.size * alignment
        checked_size(cursor, "CPU typed storage extent")
    return offsets, cursor


def _cpu_codegen_policy(program: Program) -> str:
    """Fingerprint executable controls, not user-supplied descriptive provenance.

    Diagnostic pass bisection and explicit precision provenance must remain
    distinct even if two resulting CPU programs emit identical arithmetic.
    Ordinary custom source notes must not force redundant CPU JIT compilation.
    """
    provenance = program.provenance
    diagnostics = provenance.get("optimizer_diagnostics", {})
    preparation = provenance.get("production_preparation", {})
    if not isinstance(diagnostics, Mapping) or not isinstance(preparation, Mapping):
        raise TypeError("invalid TensorIR compiler policy provenance")
    return canonical_hash(
        {
            "schema": "generativeqc.tensor.cpu-codegen-policy.v1",
            "disabled_passes": diagnostics.get("disabled_passes", []),
            "stopped_after": diagnostics.get("stopped_after"),
            "preserve_reduction_order": preparation.get(
                "preserve_reduction_order", False
            ),
            "precision": {
                key: value
                for key, value in sorted(provenance.items())
                if key.startswith("precision_")
            },
        }
    )


def _cpu_compilation_identity(program: Program, source: str) -> str:
    """Bind a prepared logical DAG to its exact emitted CPU source."""
    return canonical_hash(
        {
            "schema": "generativeqc.tensor.cpu-compilation.v2",
            "logical_hash": program.logical_hash,
            "source": source,
        }
    )


def _scaled_bilinear_helper() -> str:
    """Emit the FP64 fused quotient used by TensorIR division VJPs."""

    return r"""
static inline bool tensor_scaled_bilinear(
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
  if (dp < -limit) {
    p = 0.0;
    pe = 0.0;
  } else {
    p = std::scalbn(p, dp);
    pe = std::scalbn(pe, dp);
  }
  if (dq < -limit) {
    q = 0.0;
    qe = 0.0;
  } else {
    q = std::scalbn(q, dq);
    qe = std::scalbn(qe, dq);
  }
  const double difference = p - q;
  const double tail = difference - p;
  const double residual = (p - (difference - tail)) - (q + tail);
  const double numerator = difference + ((pe - qe) + residual);
  out = std::scalbn(numerator / (me * mf), exponent - ee - ef);
  return std::isfinite(out);
}
"""


def emit_cpu(
    program: typing.Any,
    *,
    max_bytes: typing.Any = 8 * 1024 * 1024,
    max_work: typing.Any = 100_000_000,
    max_nodes: typing.Any = 4096,
    symbol: str = "tensor_cpu",
) -> typing.Any:
    """Prepare and emit one bounded CPU program without discovering a compiler."""
    _, source, resources, _ = describe_cpu_compilation(
        program,
        max_bytes=max_bytes,
        max_work=max_work,
        max_nodes=max_nodes,
        symbol=symbol,
    )
    return source, resources


def describe_cpu_compilation(
    program: Program,
    *,
    max_bytes: int = 8 * 1024 * 1024,
    max_work: int = 100_000_000,
    max_nodes: int = 4096,
    symbol: str = "tensor_cpu",
) -> tuple[Program, str, dict[str, int], str]:
    """Lower once and return the exact source, resources, and shared JIT identity.

    This is a toolchain-free compiler query used by the public capability report
    and the native CPU JIT owner. A caller's descriptive provenance is retained
    on its Program but does not invalidate otherwise identical compiled code.
    """
    if not isinstance(program, Program):
        raise TypeError("CPU lowering requires a TensorIR Program")
    if any(node.spec.dtype == "bool" for node in program.live_nodes):
        prepared = prepare_for_backend(
            program, "cpu", allow_cpu_boolean=True, allow_cpu_where=True
        )
    else:
        prepared = prepare_for_backend(program, "cpu")
    source, resources = _emit_prepared_cpu(
        prepared,
        max_bytes=max_bytes,
        max_work=max_work,
        max_nodes=max_nodes,
        symbol=symbol,
    )
    return prepared, source, resources, _cpu_compilation_identity(prepared, source)


def _emit_prepared_cpu(
    program: typing.Any,
    *,
    max_bytes: typing.Any = 8 * 1024 * 1024,
    max_work: typing.Any = 100_000_000,
    max_nodes: typing.Any = 4096,
    symbol: str = "tensor_cpu",
) -> typing.Any:
    """Emit the supplied graph unchanged, preserving its input/output ABI.

    No scientific packed representation or implicit dtype conversion is admitted.
    Boolean programs use a distinct byte-count ABI with aligned typed fields.
    Index expressions are shared with CUDA; CUDA emission bytes are unchanged.
    """
    if not isinstance(program, Program):
        raise TypeError("CPU lowering requires a TensorIR Program")
    if (
        not isinstance(symbol, str)
        or re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", symbol) is None
    ):
        raise ValueError("CPU entry symbol must be a C identifier")
    checked_size(max_bytes, "CPU byte budget")
    checked_size(max_work, "CPU work budget")
    checked_size(max_nodes, "CPU node budget")
    if max_nodes == 0:
        raise ValueError("CPU node budget must be positive")
    nodes = program.live_nodes
    if len(nodes) > max_nodes:
        raise ValueError("CPU program exceeds node budget")
    typed = any(node.spec.dtype in ("bool", "int64") for node in nodes)
    offsets, cursor, inputs, work = {}, 0, [], 0
    for node in nodes:
        if node.op not in CPU_PRIMITIVES:
            raise ValueError(f"unsupported CPU primitive: {node.op}")
        if node.spec.dtype not in ("float64", "bool", "int64"):
            raise ValueError(
                "CPU lowering requires float64 or typed bool (with optional int64 control) semantics"
            )
        if node.spec.dtype == "int64" and node.op != "input":
            raise ValueError(f"unsupported CPU int64 primitive: {node.op}")
        if node.spec.dtype == "bool" and node.op not in (
            {"input", "constant", "concat"} | BOOLEAN_VIEWS | COMPARISONS | LOGICAL_OPS
        ):
            raise ValueError(f"unsupported CPU Boolean primitive: {node.op}")
        offsets[node], cursor = cursor, cursor + node.spec.size
        if node.op == "input":
            inputs.append(node)
        reduction = 1
        if node.op == "reduce":
            reduction = prod(node.inputs[0].spec.shape[i] for i in node.attrs["axes"])
        if node.op == "einsum":
            domains = {}
            for child, labels in zip(node.inputs, node.attrs["labels"], strict=True):
                domains.update(zip(labels, child.spec.shape, strict=True))
            reduction = prod(
                v for k, v in domains.items() if k not in node.attrs["output"]
            )
        if node.op == "concat":
            work += node.spec.size
        elif node.op in {"scatter_add", "segment_sum", "runtime_indexed_scatter_add"}:
            work += node.spec.size + node.inputs[0].spec.size
        elif node.op == "runtime_indexed_max":
            work += node.spec.size + node.inputs[1].spec.size
        else:
            work += node.spec.size * reduction * max(1, len(node.inputs))
    ni = sum(n.spec.size for n in inputs)
    no = sum(n.spec.size for n in program.outputs.values())
    arena = cursor + no
    required = 8 * (arena + 2 * ni + 3 * no)
    if typed:
        node_offsets, cursor = _byte_layout(nodes)
        offsets = dict(zip(nodes, node_offsets, strict=True))
        input_offsets, ni = _byte_layout(inputs)
        output_offsets, no = _byte_layout(program.outputs.values())
        # The detached output tail starts at an FP64-aligned byte address.
        cursor = (cursor + 7) // 8 * 8
        arena = cursor + no
        required = arena + 2 * ni + 3 * no
    if required > min(max_bytes, (1 << 63) - 1) or work > max_work:
        raise ValueError("CPU program exceeds byte/work budget")
    lines = [
        '#include "cpu_runtime.hpp"',
        *(
            [_scaled_bilinear_helper()]
            if any(n.op == "scaled_bilinear" for n in nodes)
            else []
        ),
        f"// TensorIR {program.logical_hash}; codegen-policy {_cpu_codegen_policy(program)}",
        f'extern "C" int {symbol}(const double* input, size_t ni, double* output, size_t no, size_t budget) noexcept {{',
        f"return generativeqc_tensor_cpu::run(input, ni, output, no, budget, {ni}ULL, {no}ULL, {arena}ULL, {required}ULL,",
        "[](const double* input, double* p) {",
    ]
    if typed:
        lines[-3:] = [
            f'extern "C" int {symbol}(const unsigned char* input, size_t ni, unsigned char* output, size_t no, size_t budget) noexcept {{',
            f"return generativeqc_tensor_cpu::run_typed(input, ni, output, no, budget, {ni}ULL, {no}ULL, {arena}ULL, {required}ULL,",
            "[](const unsigned char* input, unsigned char* p) {",
        ]
    input_cursor = 0
    input_number = 0
    for i, node in enumerate(nodes):
        a, shape = node.attrs, node.spec.shape

        if node.op == "concat":
            # Inputs already passed finite/domain checks. Copy each contiguous
            # block directly; avoid per-element operand searches and padding.
            if node.spec.size:
                axis = a["axis"]
                outer = prod(shape[:axis])
                unit = node.spec.itemsize if typed else 1
                stride = prod(shape[axis + 1 :]) * unit
                destination = offsets[node]
                for child in node.inputs:
                    width = child.spec.shape[axis] * stride
                    if width:
                        lines += [
                            f"for (I block = 0; block < {outer}LL; ++block) {{",
                            (
                                f"std::copy_n(p + {offsets[child]}LL + block * {width}LL, {width}LL, "
                                f"p + {destination}LL + block * {shape[axis] * stride}LL);"
                            ),
                            "}",
                        ]
                    destination += width
            continue

        def _ctype(spec: typing.Any) -> str:
            if spec.dtype == "bool":
                return "unsigned char"
            if spec.dtype == "int64":
                return "I"
            return "double"

        def read(child: typing.Any, index: typing.Any = "z") -> typing.Any:
            if typed:
                dtype = _ctype(child.spec)
                return f"generativeqc_tensor_cpu::load<{dtype}>(p + {offsets[child]}ULL + ({index}) * {child.spec.itemsize}ULL)"
            return f"p[{offsets[child]}ULL + ({index})]"

        if node.op in ("runtime_indexed_scatter_add", "runtime_indexed_max"):
            is_max = node.op == "runtime_indexed_max"
            source_node = node.inputs[1] if is_max else node.inputs[0]
            maps = node.inputs[2:] if is_max else node.inputs[1:]
            source_shape = source_node.spec.shape
            c_src = [
                _coordinate("z", source_shape, axis)
                for axis in range(len(source_shape))
            ]
            if is_max:
                init_node = node.inputs[0]
                if node.spec.size:
                    lines.append(
                        f"std::copy_n(p + {offsets[init_node]}ULL, {node.spec.size * node.spec.itemsize}ULL, p + {offsets[node]}ULL);"
                    )
            else:
                if node.spec.size:
                    lines.append(
                        f"std::fill_n(p + {offsets[node]}ULL, {node.spec.size * node.spec.itemsize}ULL, static_cast<unsigned char>(0));"
                    )
            # Validate all runtime index maps unconditionally so empty non-indexed
            # dimensions cannot skip out-of-range index checks.
            for axis, mapping in zip(a["axes"], maps, strict=True):
                lines += [
                    f"for (I idx_pos = 0; idx_pos < {mapping.spec.size}LL; ++idx_pos) {{",
                    f"const I runtime_check = {read(mapping, 'idx_pos')};",
                    f"if (runtime_check < 0 || runtime_check >= {shape[axis]}LL) return false;",
                    "}",
                ]
            selected = {}
            loop_body = []
            for ordinal, (axis, mapping) in enumerate(
                zip(a["axes"], maps, strict=True)
            ):
                var = f"runtime_index_{ordinal}"
                loop_body.append(f"const I {var} = {read(mapping, c_src[0])};")
                loop_body.append(
                    f"if ({var} < 0 || {var} >= {shape[axis]}LL) return false;"
                )
                selected[axis] = var
            target_coords = []
            src_axis = 1
            for axis in range(len(shape)):
                if axis in selected:
                    target_coords.append(selected[axis])
                else:
                    target_coords.append(c_src[src_axis])
                    src_axis += 1
            dst_idx = _flat(target_coords, shape)
            loop_body.append(f"const I dst_idx = {dst_idx};")
            loop_body.append(f"const double src_val = {read(source_node, 'z')};")
            loop_body.append(f"const double cur_val = {read(node, 'dst_idx')};")
            updated = "std::max(cur_val, src_val)" if is_max else "cur_val + src_val"
            loop_body.append(
                f"generativeqc_tensor_cpu::store<double>(p + {offsets[node]}ULL + dst_idx * 8ULL, {updated});"
            )
            lines += [
                f"for (I z = 0; z < {source_node.spec.size}LL; ++z) {{",
                *loop_body,
                "}",
                f"for (I z = 0; z < {node.spec.size}LL; ++z) {{",
                f"if (!std::isfinite({read(node, 'z')})) return false;",
                "}",
            ]
            continue

        c = [_coordinate("z", shape, axis) for axis in range(len(shape))]
        body = []
        if node.op == "input":
            if typed:
                dtype = _ctype(node.spec)
                expression = f"generativeqc_tensor_cpu::load<{dtype}>(input + {input_offsets[input_number]}ULL + z * {node.spec.itemsize}ULL)"
                if node.spec.dtype == "bool":
                    body.append(f"if ({expression} > 1) return false;")
                input_number += 1
            else:
                expression = f"input[{input_cursor}ULL + z]"
                input_cursor += node.spec.size
        elif node.op == "constant":
            boolean = node.spec.dtype == "bool"
            values = ", ".join(
                str(int(v)) if boolean else _literal(v) for v in a["values"]
            ) or ("0" if boolean else "0.0")
            dtype = "unsigned char" if boolean else "double"
            lines.append(f"static const {dtype} constant_{i}[] = {{{values}}};")
            expression = f"constant_{i}[z]"
        elif node.op in COMPARISONS:
            operator = {
                "equal": "==",
                "not_equal": "!=",
                "greater": ">",
                "greater_equal": ">=",
                "less": "<",
                "less_equal": "<=",
            }[node.op]
            expression = f"({read(node.inputs[0])} {operator} {read(node.inputs[1])})"
        elif node.op == "logical_and":
            expression = f"(static_cast<bool>({read(node.inputs[0])}) && static_cast<bool>({read(node.inputs[1])}))"
        elif node.op == "logical_or":
            expression = f"(static_cast<bool>({read(node.inputs[0])}) || static_cast<bool>({read(node.inputs[1])}))"
        elif node.op == "logical_not":
            expression = f"(!static_cast<bool>({read(node.inputs[0])}))"
        elif node.op == "where":
            # All three operands have already been materialized and checked.
            # Selection reads storage; it must not make branch evaluation lazy.
            condition, left, right = node.inputs
            expression = f"({read(condition)} ? {read(left)} : {read(right)})"
        elif node.op == "stop_gradient":
            expression = read(node.inputs[0])
        elif node.op == "runtime_indexed_select":
            source_node = node.inputs[0]
            maps = node.inputs[1:]
            source_shape = source_node.spec.shape
            for axis, mapping in zip(a["axes"], maps, strict=True):
                lines += [
                    f"for (I idx_pos = 0; idx_pos < {mapping.spec.size}LL; ++idx_pos) {{",
                    f"const I runtime_check = {read(mapping, 'idx_pos')};",
                    f"if (runtime_check < 0 || runtime_check >= {source_shape[axis]}LL) return false;",
                    "}",
                ]
            selected = {}
            for ordinal, (axis, mapping) in enumerate(
                zip(a["axes"], maps, strict=True)
            ):
                var = f"runtime_index_{ordinal}"
                body.append(f"const I {var} = {read(mapping, c[0])};")
                body.append(
                    f"if ({var} < 0 || {var} >= {source_shape[axis]}LL) return false;"
                )
                selected[axis] = var
            coords = []
            out_axis = 1
            for axis in range(len(source_shape)):
                if axis in selected:
                    coords.append(selected[axis])
                else:
                    coords.append(c[out_axis])
                    out_axis += 1
            expression = read(source_node, _flat(coords, source_shape))
        elif node.op == "add":
            body.append("double value = 0.0;")
            for child, factor in zip(node.inputs, a["coefficients"], strict=True):
                body.append(f"value += {_literal(factor)} * {read(child)};")
            expression = "value"
        elif node.op == "multiply":
            expression = f"{read(node.inputs[0])} * {read(node.inputs[1])}"
        elif node.op == "divide":
            body.append(f"const double denominator = {read(node.inputs[1])};")
            body.append("if (denominator == 0.0) return false;")
            expression = f"{read(node.inputs[0])} / denominator"
        elif node.op in TRANSCENDENTALS:
            body.append(f"const double argument = {read(node.inputs[0])};")
            if node.op in {"log", "sqrt", "power"}:
                predicate = "argument >= 0.0" if node.op == "sqrt" else "argument > 0.0"
                body.append(f"if (!({predicate})) return false;")
            function = "pow" if node.op == "power" else node.op
            arguments = "argument"
            if node.op == "power":
                arguments += ", " + _literal(a["exponent"])
            expression = f"std::{function}({arguments})"
        elif node.op == "atan2":
            expression = f"std::atan2({read(node.inputs[0])}, {read(node.inputs[1])})"
        elif node.op == "scaled_bilinear":
            body.append("double value = 0.0;")
            arguments = ", ".join(read(child) for child in node.inputs)
            body.append(
                f"if (!tensor_scaled_bilinear({arguments}, value)) return false;"
            )
            expression = "value"
        elif node.op in {"reduce", "einsum"}:
            if node.op == "reduce":
                child = node.inputs[0]
                rs = tuple(child.spec.shape[axis] for axis in a["axes"])
                coords, kept = [], iter(c)
                for axis in range(len(child.spec.shape)):
                    coords.append(
                        _coordinate("r", rs, a["axes"].index(axis))
                        if axis in a["axes"]
                        else next(kept)
                    )
                term = read(child, _flat(coords, child.spec.shape))
                factor = "1.0"
            else:
                domains = {}
                for child, labels in zip(node.inputs, a["labels"], strict=True):
                    domains.update(zip(labels, child.spec.shape, strict=True))
                reduced = tuple(k for k in sorted(domains) if k not in a["output"])
                rs = tuple(domains[k] for k in reduced)
                mapping = dict(zip(a["output"], c, strict=True))
                mapping.update(
                    (k, _coordinate("r", rs, axis)) for axis, k in enumerate(reduced)
                )
                term = " * ".join(
                    read(child, _flat([mapping[k] for k in labels], child.spec.shape))
                    for child, labels in zip(node.inputs, a["labels"], strict=True)
                )
                factor = _literal(a["coefficient"])
            body += [
                "double value = 0.0;",
                f"for (I r = 0; r < {prod(rs)}LL; ++r) value += {term};",
                "if (!std::isfinite(value)) return false;",
            ]
            expression = f"value * {factor}"
        else:
            child = node.inputs[0]
            source_shape = child.spec.shape
            if node.op == "reshape":
                index = "z"
            elif node.op == "transpose":
                source = [c[a["axes"].index(axis)] for axis in range(len(source_shape))]
                index = _flat(source, source_shape)
            elif node.op == "slice":
                index = _flat(
                    [
                        f"({coord} + {start}LL)"
                        for coord, (start, _) in zip(c, a["ranges"], strict=True)
                    ],
                    source_shape,
                )
            elif node.op == "broadcast":
                index = _flat([c[axis] for axis in a["axes"]], source_shape)
            elif node.op in {"gather", "indexed_gather"}:
                values = ", ".join(f"{value}LL" for value in a["positions"]) or "0LL"
                lines.append(f"static const I index_{i}[] = {{{values}}};")
                mapped = list(c)
                mapped[a["axis"]] = f"index_{i}[{c[a['axis']]}]"
                index = _flat(mapped, source_shape)
            elif node.op == "scatter_add":
                axis = a["axis"]
                if not source_shape[axis]:
                    expression = "0.0"
                    index = None
                else:
                    table = scatter_add_inverted_table(node)
                    values = ", ".join(f"{value}LL" for value in table)
                    lines.append(f"static const I index_{i}[] = {{{values}}};")
                    target = c[axis]
                    source = list(c)
                    source[axis] = "r"
                    body += [
                        "double value = 0.0;",
                        f"const I begin = index_{i}[{target}];",
                        f"const I end = index_{i}[{target} + 1];",
                        "for (I q = begin; q < end; ++q) {",
                        f"  const I r = index_{i}[{shape[axis] + 1}LL + q];",
                        f"  value += {read(child, _flat(source, source_shape))};",
                        "}",
                    ]
                    expression = "value"
                    index = None
            elif node.op == "segment_sum":
                axis = a["axis"]
                values = ", ".join(f"{value}LL" for value in a["offsets"])
                lines.append(f"static const I index_{i}[] = {{{values}}};")
                segment = c[axis]
                source = list(c)
                source[axis] = "r"
                body += [
                    "double value = 0.0;",
                    f"const I begin = index_{i}[{segment}];",
                    f"const I end = index_{i}[{segment} + 1];",
                    f"for (I r = begin; r < end; ++r) value += {read(child, _flat(source, source_shape))};",
                ]
                expression = "value"
                index = None
            else:
                raise ValueError(f"unsupported CPU primitive: {node.op}")
            if index is not None:
                expression = read(child, index)
        assignment = f"{read(node)} = {expression};"
        if typed:
            dtype = _ctype(node.spec)
            assignment = f"generativeqc_tensor_cpu::store<{dtype}>(p + {offsets[node]}ULL + z * {node.spec.itemsize}ULL, {expression});"
        lines += [
            f"for (I z = 0; z < {node.spec.size}LL; ++z) {{",
            *body,
            assignment,
            *(
                [f"if (!std::isfinite({read(node)})) return false;"]
                if node.spec.dtype == "float64"
                else []
            ),
            "}",
        ]
    for output_number, node in enumerate(program.outputs.values()):
        if node.spec.size:
            lines.append(
                f"std::copy_n(p + {offsets[node]}, {node.spec.size * node.spec.itemsize if typed else node.spec.size}, p + {cursor + output_offsets[output_number] if typed else cursor});"
            )
        if not typed:
            cursor += node.spec.size
    lines += ["return true; });", "}"]
    source = (
        "\n".join(lines).replace(
            '#include "cpu_runtime.hpp"',
            '#include "cpu_runtime.hpp"\nusing I = long long;',
        )
        + "\n"
    )
    return source, {
        "input_count": ni,
        "output_count": no,
        "required_bytes": required,
        "scalar_work": work,
        **({"typed_bytes": 1} if typed else {}),
    }


class NativeTensorProgram:
    """Compiled CPU-only program, with checked feeds and transactional outputs.

    ``compiler`` accepts an adapter or a zero-argument adapter factory. The
    factory runs only after bounded lowering succeeds, allowing public JIT
    callers to reject unsupported IR without discovering a local toolchain.
    Existing callers may continue supplying an already constructed adapter.
    """

    def __init__(
        self,
        program: typing.Any,
        *,
        compiler: typing.Any,
        cache: typing.Any,
        max_bytes: typing.Any = 8 * 1024 * 1024,
        max_work: typing.Any = 100_000_000,
        max_nodes: typing.Any = 4096,
        symbol: str = "tensor_cpu",
    ) -> None:
        program, source, self.resources, identity = describe_cpu_compilation(
            program,
            max_bytes=max_bytes,
            max_work=max_work,
            max_nodes=max_nodes,
            symbol=symbol,
        )
        if callable(compiler):
            compiler = compiler()
        if not isinstance(compiler, cpp_adapter.CppCompilerAdapter):
            raise TypeError("native TensorIR requires a CPU compiler adapter")
        self.program, self.max_bytes = program, max_bytes
        self.inputs = tuple(n for n in program.live_nodes if n.op == "input")
        self.identity = identity
        cache = Path(cache)
        cache.mkdir(parents=True, exist_ok=True)
        path = cache / (self.identity + ".cpp")
        cache_source(path, source)
        header = asset_path("src/tensor/cpu_runtime.hpp")
        self.artifact = compile_runtime(
            compiler,
            cache,
            path,
            headers=(header,),
            options=("-ffp-contract=off", f"-I{header.parent}"),
        )
        self.library = ct.CDLL(str(self.artifact.library))
        self.call = getattr(self.library, symbol)
        self.pointer_type = ct.POINTER(
            ct.c_ubyte if self.resources.get("typed_bytes") else ct.c_double
        )
        self.call.argtypes = [
            self.pointer_type,
            ct.c_size_t,
            self.pointer_type,
            ct.c_size_t,
            ct.c_size_t,
        ]
        self.call.restype = ct.c_int

    def execute(self, feeds: typing.Any) -> typing.Any:
        """Reject wrong shapes/dtypes/NaNs before calling the checked native ABI."""
        if not isinstance(feeds, Mapping):
            raise TypeError("CPU tensor feeds must be a mapping")
        values = []
        for node in self.inputs:
            name = node.attrs["name"]
            if name not in feeds:
                raise ValueError(f"missing tensor input: {name}")
            value = np.asarray(feeds[name])
            if (
                value.shape != node.spec.shape
                or value.dtype != np.dtype(node.spec.dtype)
                or not np.isfinite(value).all()
            ):
                raise ValueError(f"invalid {node.spec.dtype} tensor input: {name}")
            for symmetry in node.spec.symmetries:
                if not np.allclose(
                    value,
                    symmetry.sign * value.transpose(symmetry.permutation),
                    atol=1e-11,
                    rtol=1e-10,
                ):
                    raise ValueError(f"input {name} violates its declared symmetry")
            values.append(value.reshape(-1))
        typed = self.resources.get("typed_bytes", False)
        if typed:
            packed = np.zeros(self.resources["input_count"], dtype=np.uint8)
            input_offsets, _ = _byte_layout(self.inputs)
            for offset, value in zip(input_offsets, values, strict=True):
                raw = np.ascontiguousarray(value).view(np.uint8)
                packed[offset : offset + raw.size] = raw
        else:
            packed = np.concatenate(values) if values else np.empty(0)
        output = np.empty(
            self.resources["output_count"], dtype=np.uint8 if typed else np.float64
        )
        code = self.call(
            packed.ctypes.data_as(self.pointer_type),
            packed.size,
            output.ctypes.data_as(self.pointer_type),
            output.size,
            self.max_bytes,
        )
        if code:
            raise ValueError(f"native CPU tensor evaluation failed ({code})")
        result, cursor = {}, 0
        output_offsets = _byte_layout(self.program.outputs.values())[0] if typed else []
        for number, (name, node) in enumerate(self.program.outputs.items()):
            if typed:
                cursor = output_offsets[number]
                value = output[
                    cursor : cursor + node.spec.size * node.spec.itemsize
                ].view(np.dtype(node.spec.dtype))
            else:
                value = output[cursor : cursor + node.spec.size]
            if node.spec.dtype == "bool":
                # The scientific immutable helper deliberately converts to FP64.
                # Boolean publication must retain its dtype on a bytes owner.
                result[name] = np.frombuffer(value.tobytes(), dtype=np.bool_).reshape(
                    node.spec.shape
                )
            else:
                result[name] = immutable(value.reshape(node.spec.shape))
            cursor += node.spec.size
        return result
