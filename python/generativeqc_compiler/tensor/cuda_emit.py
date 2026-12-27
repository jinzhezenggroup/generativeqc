"""Emit one native CUDA executor per immutable TensorIR execution plan.

Python generates the whole launch/contraction sequence ahead of time. Runtime
host code only moves data and schedules device work; all tensor arithmetic,
including general einsums and denominators, executes on the allocated GPU.
"""

from __future__ import annotations

import typing
from math import prod

from .cuda_dtype import scalar_type, storage_ctype
from .cuda_gemm import gemm_contract
from .cuda_plan import (
    ALIGNMENT,
    ELEMENTWISE,
    TensorPlan,
    _index_table_values,
    aligned,
    static_data_slices,
    strides,
)
from .cuda_reduction import (
    cooperative_reduction_provider,
)
from .ir import BINARY_TRANSCENDENTALS, COMPARISONS, TRANSCENDENTALS
from .rational_power import emit_rational_power_statements
from .scaled_arithmetic import emit_scaled_bilinear
from .transpose_lowering import coalesce_transpose as _coalesce_transpose

_U32_LIMIT = 0x7FFFFFFF


def _integer(value: typing.Any) -> str:
    return f"{value}LL"


def _uint(value: typing.Any) -> str:
    return f"{int(value)}u"


def _coord_u32(linear: str, shape: tuple[int, ...], axis: int) -> str:
    """Compact 32-bit unsigned coordinate decode omitting redundant /1 and %dim."""
    stride = max(1, prod(shape[axis + 1 :]))
    extent = max(1, shape[axis])
    if axis == 0:
        return linear if stride == 1 else f"(({linear}) / {_uint(stride)})"
    if stride == 1:
        return f"(({linear}) % {_uint(extent)})"
    return f"((({linear}) / {_uint(stride)}) % {_uint(extent)})"


def _tiled_transpose_info(plan: typing.Any, i: int) -> tuple[int, int, int] | None:
    """Return ``(batch, m, n)`` when step ``i`` qualifies for 2D/3D SMEM transpose."""
    step = plan.steps[i]
    node = step.node
    if (
        step.virtual
        or step.gemm != "none"
        or node.op != "transpose"
        or not node.spec.size
        or step.layout is None
        or not step.layout.is_c_contiguous
    ):
        return None
    src_step = plan.steps[step.inputs[0]]
    if (
        src_step.virtual
        or src_step.layout is None
        or not src_step.layout.is_c_contiguous
    ):
        return None
    c_shape, c_axes = _coalesce_transpose(node.spec.shape, tuple(node.attrs["axes"]))
    if len(c_shape) == 2 and c_axes == (1, 0) and c_shape[0] >= 16 and c_shape[1] >= 16:
        return (1, int(c_shape[0]), int(c_shape[1]))
    if (
        len(c_shape) == 3
        and c_axes == (0, 2, 1)
        and c_shape[1] >= 16
        and c_shape[2] >= 16
    ):
        return (int(c_shape[0]), int(c_shape[1]), int(c_shape[2]))
    return None


def _general_transpose_plan(
    plan: typing.Any, i: int
) -> tuple[tuple[int, ...], tuple[int, ...]] | None:
    """Classify materialized C-contiguous N-D transposes for SMEM tiling.

    Returns ``(c_shape, c_axes)`` when the coalesced rank is at least 3,
    the innermost source and destination axes differ, and both have extent >= 16
    (allowing coalesced 32x32 or 16x16 shared-memory tiling).
    """
    step = plan.steps[i]
    node = step.node
    if (
        step.virtual
        or step.gemm != "none"
        or node.op != "transpose"
        or not node.spec.size
        or step.layout is None
        or not step.layout.is_c_contiguous
    ):
        return None
    src_step = plan.steps[step.inputs[0]]
    if (
        src_step.virtual
        or src_step.layout is None
        or not src_step.layout.is_c_contiguous
    ):
        return None
    c_shape, c_axes = _coalesce_transpose(node.spec.shape, tuple(node.attrs["axes"]))
    rank = len(c_shape)
    if rank >= 3 and c_axes[-1] != rank - 1:
        n_out = int(c_shape[-1])
        n_in = int(c_shape[c_axes.index(rank - 1)])
        if n_in >= 16 and n_out >= 16:
            return (c_shape, c_axes)
    return None


def _tiled_transpose_tile_size(m: int, n: int) -> int:
    """Select 32x32 SMEM tiling for >=32 matrices and 16x16 for 16..31 matrices."""
    return 32 if (m >= 32 and n >= 32) else 16


def _tiled_transpose_kernel(plan: typing.Any, i: int, prefix: typing.Any = "") -> str:
    """Emit a bank-conflict-free 32x32 or 16x16 shared-memory tiled transpose kernel."""
    info = _tiled_transpose_info(plan, i)
    if info is None:
        raise ValueError("tiled transpose kernel requires a qualifying transpose step")
    batch, m, n = info
    step = plan.steps[i]
    src_step = plan.steps[step.inputs[0]]
    ty = storage_ctype(step.node.spec.dtype)
    tile = _tiled_transpose_tile_size(m, n)
    m_tiles = (m + tile - 1) // tile
    n_tiles = (n + tile - 1) // tile
    tiles_per_batch = m_tiles * n_tiles
    total_tiles = batch * tiles_per_batch
    mat_elems = m * n
    use_u32 = total_tiles <= _U32_LIMIT
    t_ty = "unsigned int" if use_u32 else "I"
    tot_lit = _uint(total_tiles) if use_u32 else _integer(total_tiles)
    tpb_lit = _uint(tiles_per_batch) if use_u32 else _integer(tiles_per_batch)
    nt_lit = _uint(n_tiles) if use_u32 else _integer(n_tiles)
    if batch == 1:
        tile_decode = (
            f"        const {t_ty} tm = tile / {nt_lit};\n"
            f"        const {t_ty} tn = tile - tm * {nt_lit};\n"
            "        const I b_off = 0LL;"
        )
    else:
        tile_decode = (
            f"        const {t_ty} bi = tile / {tpb_lit};\n"
            f"        const {t_ty} rem = tile - bi * {tpb_lit};\n"
            f"        const {t_ty} tm = rem / {nt_lit};\n"
            f"        const {t_ty} tn = rem - tm * {nt_lit};\n"
            f"        const I b_off = static_cast<I>(bi) * {_integer(mat_elems)};"
        )
    if tile == 32:
        return f"""__global__ void {prefix}kernel_{i}(unsigned char* p, int*) {{
    __shared__ {ty} tile_buf[32][33];
    const {ty}* __restrict__ src = reinterpret_cast<const {ty}*>(p + {src_step.offset});
    {ty}* __restrict__ dst = reinterpret_cast<{ty}*>(p + {step.offset});
    const unsigned int lx = threadIdx.x & 31u;
    const unsigned int ly = threadIdx.x >> 5;
    for ({t_ty} tile = static_cast<{t_ty}>(blockIdx.x); tile < {tot_lit}; tile += static_cast<{t_ty}>(gridDim.x)) {{
{tile_decode}
        // Coalesced read from src[bi, j, i] (shape (batch, n, m)) into tile_buf[ly+row][lx].
        const I src_i = static_cast<I>(tm) * 32LL + static_cast<I>(lx);
        const I src_j0 = static_cast<I>(tn) * 32LL + static_cast<I>(ly);
        if (src_i < {_integer(m)}) {{
#pragma unroll
            for (int row = 0; row < 32; row += 8) {{
                const I src_j = src_j0 + static_cast<I>(row);
                if (src_j < {_integer(n)}) {{
                    tile_buf[ly + static_cast<unsigned int>(row)][lx] = src[b_off + src_j * {_integer(m)} + src_i];
                }}
            }}
        }}
        __syncthreads();
        // Coalesced write to dst[bi, i, j] (shape (batch, m, n)) from tile_buf[lx][ly+row].
        const I dst_i0 = static_cast<I>(tm) * 32LL + static_cast<I>(ly);
        const I dst_j = static_cast<I>(tn) * 32LL + static_cast<I>(lx);
        if (dst_j < {_integer(n)}) {{
#pragma unroll
            for (int row = 0; row < 32; row += 8) {{
                const I dst_i = dst_i0 + static_cast<I>(row);
                if (dst_i < {_integer(m)}) {{
                    dst[b_off + dst_i * {_integer(n)} + dst_j] = tile_buf[lx][ly + static_cast<unsigned int>(row)];
                }}
            }}
        }}
        __syncthreads();
    }}
}}"""
    return f"""__global__ void {prefix}kernel_{i}(unsigned char* p, int*) {{
    __shared__ {ty} tile_buf[16][17];
    const {ty}* __restrict__ src = reinterpret_cast<const {ty}*>(p + {src_step.offset});
    {ty}* __restrict__ dst = reinterpret_cast<{ty}*>(p + {step.offset});
    const unsigned int lx = threadIdx.x & 15u;
    const unsigned int ly = threadIdx.x >> 4;
    for ({t_ty} tile = static_cast<{t_ty}>(blockIdx.x); tile < {tot_lit}; tile += static_cast<{t_ty}>(gridDim.x)) {{
{tile_decode}
        // Coalesced read from src[bi, j, i] (shape (batch, n, m)) into tile_buf[ly][lx].
        const I src_i = static_cast<I>(tm) * 16LL + static_cast<I>(lx);
        const I src_j = static_cast<I>(tn) * 16LL + static_cast<I>(ly);
        if (src_j < {_integer(n)} && src_i < {_integer(m)}) {{
            tile_buf[ly][lx] = src[b_off + src_j * {_integer(m)} + src_i];
        }}
        __syncthreads();
        // Coalesced write to dst[bi, i, j] (shape (batch, m, n)) from tile_buf[lx][ly].
        const I dst_i = static_cast<I>(tm) * 16LL + static_cast<I>(ly);
        const I dst_j = static_cast<I>(tn) * 16LL + static_cast<I>(lx);
        if (dst_i < {_integer(m)} && dst_j < {_integer(n)}) {{
            dst[b_off + dst_i * {_integer(n)} + dst_j] = tile_buf[lx][ly];
        }}
        __syncthreads();
    }}
}}"""


def _general_transpose_kernel(plan: typing.Any, i: int, prefix: typing.Any = "") -> str:
    """Emit a coalesced N-D shared-memory tiled CUDA transpose kernel."""
    tr_plan = _general_transpose_plan(plan, i)
    if tr_plan is None:
        raise ValueError(
            "general transpose kernel requires a qualifying transpose step"
        )
    c_shape, c_axes = tr_plan
    step = plan.steps[i]
    src_step = plan.steps[step.inputs[0]]
    ty = storage_ctype(step.node.spec.dtype)
    rank = len(c_shape)
    src_c_shape = [0] * rank
    for out_ax, src_ax in enumerate(c_axes):
        src_c_shape[src_ax] = int(c_shape[out_ax])
    src_c_strides = strides(tuple(src_c_shape))
    dst_c_strides = strides(tuple(int(d) for d in c_shape))

    # General N-D shared-memory tiled transpose over (src_last, dst_last).
    out_of_src_last = c_axes.index(rank - 1)
    src_of_out_last = c_axes[-1]
    n_in = int(c_shape[out_of_src_last])
    n_out = int(c_shape[-1])
    tile = _tiled_transpose_tile_size(n_in, n_out)
    ti_tiles = (n_in + tile - 1) // tile
    tj_tiles = (n_out + tile - 1) // tile
    tiles_per_outer = ti_tiles * tj_tiles
    other_axes = [ax for ax in range(rank - 1) if ax != out_of_src_last]
    other_dims = [int(c_shape[ax]) for ax in other_axes]
    outer_count = prod(other_dims) if other_dims else 1
    total_tiles = outer_count * tiles_per_outer
    use_u32 = total_tiles <= _U32_LIMIT
    t_ty = "unsigned int" if use_u32 else "I"
    tot_lit = _uint(total_tiles) if use_u32 else _integer(total_tiles)
    tpo_lit = _uint(tiles_per_outer) if use_u32 else _integer(tiles_per_outer)
    tj_lit = _uint(tj_tiles) if use_u32 else _integer(tj_tiles)

    decode_lines = [
        f"        const {t_ty} outer_idx = tile / {tpo_lit};",
        f"        const {t_ty} mn_tile = tile - outer_idx * {tpo_lit};",
        f"        const {t_ty} ti = mn_tile / {tj_lit};",
        f"        const {t_ty} tj = mn_tile - ti * {tj_lit};",
        f"        {t_ty} rem = outer_idx;",
    ]
    src_base_terms: list[str] = []
    dst_base_terms: list[str] = []
    for pos in reversed(range(len(other_axes))):
        ax = other_axes[pos]
        dim = other_dims[pos]
        if pos == 0:
            decode_lines.append(f"        const I oc_{pos} = static_cast<I>(rem);")
        else:
            d_lit = _uint(dim) if use_u32 else _integer(dim)
            decode_lines.append(f"        const {t_ty} q_{pos} = rem / {d_lit};")
            decode_lines.append(
                f"        const I oc_{pos} = static_cast<I>(rem - q_{pos} * {d_lit});"
            )
            decode_lines.append(f"        rem = q_{pos};")
        src_base_terms.append(f"oc_{pos} * {_integer(src_c_strides[c_axes[ax]])}")
        dst_base_terms.append(f"oc_{pos} * {_integer(dst_c_strides[ax])}")
    decode_lines.append(f"        const I src_base = {' + '.join(src_base_terms)};")
    decode_lines.append(f"        const I dst_base = {' + '.join(dst_base_terms)};")

    src_stride_out = _integer(src_c_strides[src_of_out_last])
    dst_stride_in = _integer(dst_c_strides[out_of_src_last])
    if tile == 32:
        return f"""__global__ void {prefix}kernel_{i}(unsigned char* p, int*) {{
    __shared__ {ty} tile_buf[32][33];
    const {ty}* __restrict__ src = reinterpret_cast<const {ty}*>(p + {src_step.offset});
    {ty}* __restrict__ dst = reinterpret_cast<{ty}*>(p + {step.offset});
    const unsigned int lx = threadIdx.x & 31u;
    const unsigned int ly = threadIdx.x >> 5;
    for ({t_ty} tile = static_cast<{t_ty}>(blockIdx.x); tile < {tot_lit}; tile += static_cast<{t_ty}>(gridDim.x)) {{
{chr(10).join(decode_lines)}
        const I src_i = static_cast<I>(ti) * 32LL + static_cast<I>(lx);
        const I src_j0 = static_cast<I>(tj) * 32LL + static_cast<I>(ly);
        if (src_i < {_integer(n_in)}) {{
#pragma unroll
            for (int row = 0; row < 32; row += 8) {{
                const I src_j = src_j0 + static_cast<I>(row);
                if (src_j < {_integer(n_out)}) {{
                    tile_buf[ly + static_cast<unsigned int>(row)][lx] = src[src_base + src_j * {src_stride_out} + src_i];
                }}
            }}
        }}
        __syncthreads();
        const I dst_i0 = static_cast<I>(ti) * 32LL + static_cast<I>(ly);
        const I dst_j = static_cast<I>(tj) * 32LL + static_cast<I>(lx);
        if (dst_j < {_integer(n_out)}) {{
#pragma unroll
            for (int row = 0; row < 32; row += 8) {{
                const I dst_i = dst_i0 + static_cast<I>(row);
                if (dst_i < {_integer(n_in)}) {{
                    dst[dst_base + dst_i * {dst_stride_in} + dst_j] = tile_buf[lx][ly + static_cast<unsigned int>(row)];
                }}
            }}
        }}
        __syncthreads();
    }}
}}"""
    return f"""__global__ void {prefix}kernel_{i}(unsigned char* p, int*) {{
    __shared__ {ty} tile_buf[16][17];
    const {ty}* __restrict__ src = reinterpret_cast<const {ty}*>(p + {src_step.offset});
    {ty}* __restrict__ dst = reinterpret_cast<{ty}*>(p + {step.offset});
    const unsigned int lx = threadIdx.x & 15u;
    const unsigned int ly = threadIdx.x >> 4;
    for ({t_ty} tile = static_cast<{t_ty}>(blockIdx.x); tile < {tot_lit}; tile += static_cast<{t_ty}>(gridDim.x)) {{
{chr(10).join(decode_lines)}
        const I src_i = static_cast<I>(ti) * 16LL + static_cast<I>(lx);
        const I src_j = static_cast<I>(tj) * 16LL + static_cast<I>(ly);
        if (src_j < {_integer(n_out)} && src_i < {_integer(n_in)}) {{
            tile_buf[ly][lx] = src[src_base + src_j * {src_stride_out} + src_i];
        }}
        __syncthreads();
        const I dst_i = static_cast<I>(ti) * 16LL + static_cast<I>(ly);
        const I dst_j = static_cast<I>(tj) * 16LL + static_cast<I>(lx);
        if (dst_i < {_integer(n_in)} && dst_j < {_integer(n_out)}) {{
            dst[dst_base + dst_i * {dst_stride_in} + dst_j] = tile_buf[lx][ly];
        }}
        __syncthreads();
    }}
}}"""


def _scale_expr(expr: str, coeff: tuple[int, int], scalar: typing.Any) -> str:
    """Multiply by a rational coefficient, eliding unit and neg-unit FP multiplies."""
    num, den = coeff
    if num == den:
        return expr
    if num == -den:
        return f"(-({expr}))"
    return f"{scalar.intrinsic('mul')}({expr}, {scalar.literal(coeff)})"


def _coordinate(linear: typing.Any, shape: typing.Any, axis: typing.Any) -> str:
    # Empty kernels/accessors are never executed, but CUDA still compiles
    # their bodies. Avoid constant division by zero even in unreachable code.
    return f"(({linear}) / {_integer(max(1, prod(shape[axis + 1 :])))} % {_integer(max(1, shape[axis]))})"


def _flat(coordinates: typing.Any, shape: typing.Any) -> str:
    return (
        " + ".join(
            f"({coord}) * {_integer(stride)}"
            for coord, stride in zip(coordinates, strides(shape), strict=True)
        )
        or "0LL"
    )


def _physical_index(layout: typing.Any, logical: typing.Any = "z") -> typing.Any:
    if layout.is_c_contiguous:
        return logical
    return (
        " + ".join(
            f"({_coordinate(logical, layout.shape, axis)}) * {_integer(stride)}"
            for axis, stride in enumerate(layout.element_strides)
        )
        or "0LL"
    )


def _logical_index(layout: typing.Any, physical: typing.Any = "z") -> typing.Any:
    if layout.is_c_contiguous:
        return physical
    shape = tuple(layout.shape[axis] for axis in layout.order)
    coordinates = [None] * len(shape)
    for axis, logical_axis in enumerate(layout.order):
        coordinates[logical_axis] = _coordinate(physical, shape, axis)
    return _flat(coordinates, layout.shape)


def _name(prefix: typing.Any, base: typing.Any) -> typing.Any:
    return f"{prefix}{base}"


def _read(
    operand: typing.Any, index: typing.Any, prefix: typing.Any = ""
) -> typing.Any:
    return f"{_name(prefix, f'read_{operand}')}(p, {index}, error)"


def _value_precision(plan: typing.Any, i: int) -> typing.Any:
    return plan.precision_by_node[plan.steps[i].node]


def _reduce_source_index(
    node: typing.Any, logical: str = "z", reduction: str = "r"
) -> tuple[str, int]:
    """Return the flattened source index and reduction extent for reduce."""

    source_shape = node.inputs[0].spec.shape
    reduction_shape = tuple(source_shape[axis] for axis in node.attrs["axes"])
    output_coordinates = [
        _coordinate(logical, node.spec.shape, axis)
        for axis in range(len(node.spec.shape))
    ]
    source, cursor = [], 0
    for axis in range(len(source_shape)):
        if axis in node.attrs["axes"]:
            source.append(
                _coordinate(reduction, reduction_shape, node.attrs["axes"].index(axis))
            )
        else:
            source.append(output_coordinates[cursor])
            cursor += 1
    return _flat(source, source_shape), int(prod(reduction_shape))


def _einsum_reduction_term(
    plan: typing.Any,
    i: int,
    prefix: typing.Any = "",
    *,
    logical: str = "z",
    reduction: str = "r",
    read: typing.Callable = _read,
) -> tuple[str, int]:
    """Return one einsum reduction term and its flattened reduction extent."""

    step = plan.steps[i]
    node = step.node
    if node.op != "einsum":
        raise ValueError("einsum reduction term requires a TensorIR einsum node")
    domains: dict[str, int] = {}
    for child, labels in zip(node.inputs, node.attrs["labels"], strict=True):
        domains.update(zip(labels, child.spec.shape, strict=True))
    reduced = tuple(
        label for label in sorted(domains) if label not in node.attrs["output"]
    )
    reduction_shape = tuple(domains[label] for label in reduced)
    output_coordinates = [
        _coordinate(logical, node.spec.shape, axis)
        for axis in range(len(node.spec.shape))
    ]
    mapping = dict(zip(node.attrs["output"], output_coordinates, strict=True))
    mapping.update(
        (label, _coordinate(reduction, reduction_shape, axis))
        for axis, label in enumerate(reduced)
    )
    values = [
        read(
            child,
            _flat(
                [mapping[label] for label in labels],
                plan.steps[child].node.spec.shape,
            ),
            prefix,
        )
        for child, labels in zip(step.inputs, node.attrs["labels"], strict=True)
    ]
    scalar = scalar_type(node.spec.dtype)
    mul = scalar.intrinsic("mul")
    term = values[0]
    for value in values[1:]:
        term = f"{mul}({term}, {value})"
    return term, int(prod(reduction_shape))


def _convert(value: str, source: typing.Any, target: typing.Any) -> str:
    if source.dtype == target.dtype:
        return value
    if source.dtype == "float64" and target.dtype == "float32":
        return f"__double2float_rn({value})"
    if source.dtype == "float32" and target.dtype == "float64":
        return f"static_cast<double>({value})"
    raise ValueError("unsupported TensorIR CUDA precision conversion")


def _concat_value(
    plan: TensorPlan, step: typing.Any, prefix: str, read: typing.Callable
) -> str:
    """Read one joined element with at most log2(64) branch comparisons."""
    node = step.node
    if not node.spec.size:
        zero = (
            "static_cast<unsigned char>(0)"
            if node.spec.dtype == "bool"
            else scalar_type(node.spec.dtype).zero
        )
        return f"return {zero};"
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
            index = f"row * {_integer(width)} + column - {_integer(start)}"
            return f"return {read(child, index, prefix)};"
        middle = (begin + end) // 2
        return (
            f"if (column < {_integer(spans[middle][0])}) {{\n{emit(begin, middle)}\n}}"
            f" else {{\n{emit(middle, end)}\n}}"
        )

    # Child accessors resolve physical layout and virtual views. Each logical
    # element reads exactly one span, even if an operand occurs multiple times.
    return (
        f"const I row = z / {_integer(row_width)};\n"
        f"const I column = z % {_integer(row_width)};\n"
        f"{emit(0, len(spans))}"
    )


def _value(
    plan: typing.Any,
    i: typing.Any,
    prefix: typing.Any = "",
    *,
    read: typing.Callable = _read,
) -> typing.Any:
    """Emit scalar evaluation with each original arithmetic error boundary."""
    step = plan.steps[i]
    node, a, args = step.node, step.node.attrs, step.inputs
    if node.spec.dtype == "int64":
        raise ValueError("int64 TensorIR controls are read-only CUDA inputs")
    shape = node.spec.shape
    c = [_coordinate("z", shape, axis) for axis in range(len(shape))]
    if node.op == "concat":
        return _concat_value(plan, step, prefix, read)
    if node.op in COMPARISONS:
        op_ty = scalar_type(plan.steps[args[0]].node.spec.dtype).ctype
        operator = {
            "equal": "==",
            "not_equal": "!=",
            "greater": ">",
            "greater_equal": ">=",
            "less": "<",
            "less_equal": "<=",
        }[node.op]
        return (
            f"const {op_ty} lhs = {read(args[0], 'z', prefix)};\n"
            f"const {op_ty} rhs = {read(args[1], 'z', prefix)};\n"
            f"return static_cast<unsigned char>(lhs {operator} rhs);"
        )
    if node.op == "logical_not":
        return (
            f"return static_cast<unsigned char>(!({read(args[0], 'z', prefix)} != 0));"
        )
    if node.op in ("logical_and", "logical_or"):
        operator = "&&" if node.op == "logical_and" else "||"
        return (
            f"const unsigned char lhs = {read(args[0], 'z', prefix)};\n"
            f"const unsigned char rhs = {read(args[1], 'z', prefix)};\n"
            f"return static_cast<unsigned char>((lhs != 0) {operator} (rhs != 0));"
        )
    if node.op == "where":
        scalar = scalar_type(node.spec.dtype)
        # Evaluate both branches eagerly before selection so domain/finiteness
        # diagnostics on the unselected branch are never bypassed by fusion.
        return (
            f"const unsigned char cond = {read(args[0], 'z', prefix)};\n"
            f"const {scalar.ctype} left = {read(args[1], 'z', prefix)};\n"
            f"const {scalar.ctype} right = {read(args[2], 'z', prefix)};\n"
            "return cond ? left : right;"
        )
    if node.op == "stop_gradient":
        return f"return {read(args[0], 'z', prefix)};"
    if node.op in (
        "reshape",
        "transpose",
        "slice",
        "broadcast",
        "gather",
        "indexed_gather",
    ):
        child = args[0]
        if node.spec.size == 0:
            zero = (
                "static_cast<unsigned char>(0)"
                if node.spec.dtype == "bool"
                else scalar_type(node.spec.dtype).zero
            )
            return f"return {zero};"
        source_shape = plan.steps[child].node.spec.shape
        use_u32_view = node.spec.size <= _U32_LIMIT
        if node.op == "reshape":
            index = "z"
        elif node.op == "transpose":
            c_shape, c_axes = _coalesce_transpose(shape, tuple(a["axes"]))
            if len(c_shape) <= 1 or c_axes == tuple(range(len(c_shape))):
                index = "z"
            else:
                src_c_shape = [0] * len(c_shape)
                for out_ax, src_ax in enumerate(c_axes):
                    src_c_shape[src_ax] = c_shape[out_ax]
                if use_u32_view:
                    c_tr = [
                        f"static_cast<I>({_coord_u32('static_cast<unsigned int>(z)', c_shape, ax)})"
                        for ax in range(len(c_shape))
                    ]
                else:
                    c_tr = [_coordinate("z", c_shape, ax) for ax in range(len(c_shape))]
                src_coords = [
                    c_tr[c_axes.index(src_ax)] for src_ax in range(len(src_c_shape))
                ]
                index = _flat(src_coords, tuple(src_c_shape))
        elif node.op == "slice":
            if use_u32_view:
                c_sl = [
                    f"static_cast<I>({_coord_u32('static_cast<unsigned int>(z)', shape, ax)})"
                    for ax in range(len(shape))
                ]
            else:
                c_sl = c
            index = _flat(
                [
                    f"({coord} + {_integer(start)})" if start else coord
                    for coord, (start, _) in zip(c_sl, a["ranges"], strict=True)
                ],
                source_shape,
            )
        elif node.op == "broadcast":
            b_axes = tuple(a["axes"])
            if not b_axes:
                index = "0LL"
            else:
                src_st = strides(source_shape)
                out_st = [0] * len(shape)
                for src_ax, out_ax in enumerate(b_axes):
                    out_st[out_ax] += src_st[src_ax]
                index = (
                    _coalesced_reduction_offset(
                        "z", shape, tuple(out_st), use_u32_r=use_u32_view
                    )
                    or "0LL"
                )
        else:
            table = dict(plan.index_tables)[i]
            if use_u32_view:
                c_g = [
                    f"static_cast<I>({_coord_u32('static_cast<unsigned int>(z)', shape, ax)})"
                    for ax in range(len(shape))
                ]
            else:
                c_g = list(c)
            c_g[a["axis"]] = (
                f"reinterpret_cast<const I*>(p + {table})[{c_g[a['axis']]}]"
            )
            index = _flat(c_g, source_shape)
        return f"return {read(child, index, prefix)};"
    scalar = scalar_type(node.spec.dtype)
    precision = _value_precision(plan, i)
    accumulator = scalar_type(precision.accumulation_dtype)
    ty, add, mul = scalar.ctype, scalar.intrinsic("add"), scalar.intrinsic("mul")
    acc_ty = accumulator.ctype
    acc_add = accumulator.intrinsic("add")
    reduction_pragma = (
        ""
        if plan.schedule.reduction_unroll == 1
        else f"#pragma unroll {plan.schedule.reduction_unroll}\n"
    )
    if node.op == "cast":
        child = args[0]
        source = scalar_type(plan.steps[child].node.spec.dtype)
        value = read(child, "z", prefix)
        # FP32 -> FP64 is exact; FP64 -> FP32 is explicit RN conversion.
        converted = _convert(value, source, scalar)
        return f"return finite({converted}, error, {i});"
    if node.op == "add":
        terms = []
        for child, factor in zip(args, a["coefficients"], strict=True):
            num, den = factor
            val = read(child, "z", prefix)
            if num == den:
                terms.append(val)
            elif num == -den:
                terms.append(f"(-({val}))")
            else:
                terms.append(f"{mul}({scalar.literal(factor)}, {val})")
        # Accumulate from +0.0 to preserve IEEE-754 signed-zero parity with the
        # reference interpreter while eliding 1*x / -1*x FP multiplies.
        lines = [f"{ty} value = {scalar.zero};"]
        for term in terms:
            lines.append(f"value = {add}(value, {term});")
        return "\n".join([*lines, f"return finite(value, error, {i});"])
    if node.op == "multiply":
        return f"return finite({mul}({read(args[0], 'z', prefix)}, {read(args[1], 'z', prefix)}), error, {i});"
    if node.op == "divide":
        return f"return quotient({read(args[0], 'z', prefix)}, {read(args[1], 'z', prefix)}, error, {i});"
    if node.op == "scaled_bilinear":
        operands = ", ".join(read(child, "z", prefix) for child in args)
        return f"return {prefix}scaled_bilinear({operands}, error, {i});"
    if node.op in TRANSCENDENTALS:
        lines = [f"const {ty} x = {read(args[0], 'z', prefix)};"]
        if node.op in ("log", "power", "sqrt"):
            predicate = "x >= 0.0" if node.op == "sqrt" else "x > 0.0"
            lines.append(
                f"if (!({predicate})) {{ atomicCAS(error, 0, -{len(plan.steps) + i + 1}); return 0.0; }}"
            )
        if node.op == "power":
            div_op = scalar.intrinsic("div")
            lowered = emit_rational_power_statements(
                "x",
                a["exponent"],
                ctype=ty,
                one_literal=scalar.literal((1, 1)),
                mul=lambda lhs, rhs: f"{mul}({lhs}, {rhs})",
                div=lambda lhs, rhs: f"{div_op}({lhs}, {rhs})",
                sqrt=lambda arg: f"::sqrt{scalar.suffix}({arg})",
                cbrt=lambda arg: f"::cbrt{scalar.suffix}({arg})",
                rsqrt=lambda arg: f"::rsqrt{scalar.suffix}({arg})",
                prefix=f"pw_{i}",
            )
            if lowered is not None:
                setup_lines, expr = lowered
                lines.extend(setup_lines)
                lines.append(f"return finite({expr}, error, {i});")
                return "\n".join(lines)
        function = ("pow" if node.op == "power" else node.op) + scalar.suffix
        arguments = "x"
        if node.op == "power":
            arguments += ", " + scalar.literal(a["exponent"])
        lines.append(f"return finite(::{function}({arguments}), error, {i});")
        return "\n".join(lines)
    if node.op in BINARY_TRANSCENDENTALS:
        # atan2(y, x) is finite for all finite inputs; CUDA provides ::atan2/::atan2f.
        function = node.op + scalar.suffix
        return (
            f"const {ty} y = {read(args[0], 'z', prefix)};\n"
            f"const {ty} x = {read(args[1], 'z', prefix)};\n"
            f"return finite(::{function}(y, x), error, {i});"
        )
    if node.op == "einsum":
        if node.spec.size == 0:
            return f"return {scalar.zero};"
        domains_e: dict[str, int] = {}
        for child_n, labels in zip(node.inputs, a["labels"], strict=True):
            domains_e.update(zip(labels, child_n.spec.shape, strict=True))
        out_lbls = tuple(a["output"])
        reduced = tuple(lbl for lbl in sorted(domains_e) if lbl not in out_lbls)
        red_size = int(prod(domains_e[lbl] for lbl in reduced))
        if red_size == 0:
            narrowed0 = _convert(accumulator.zero, accumulator, scalar)
            return f"return finite({_scale_expr(narrowed0, tuple(a['coefficient']), scalar)}, error, {i});"
        use_u32_z = node.spec.size <= _U32_LIMIT
        lines_e: list[str] = []
        coord_vars: dict[str, str] = {}
        if len(out_lbls) == 1:
            coord_vars[out_lbls[0]] = "z"
        elif out_lbls:
            if use_u32_z:
                lines_e.append("unsigned int rem_z = static_cast<unsigned int>(z);")
                for ax in range(len(out_lbls) - 1, 0, -1):
                    d_lit = _uint(shape[ax])
                    lines_e.append(f"const unsigned int qz_{ax} = rem_z / {d_lit};")
                    lines_e.append(
                        f"const I oz_{ax} = static_cast<I>(rem_z - qz_{ax} * {d_lit});"
                    )
                    lines_e.append(f"rem_z = qz_{ax};")
                    coord_vars[out_lbls[ax]] = f"oz_{ax}"
                lines_e.append("const I oz_0 = static_cast<I>(rem_z);")
                coord_vars[out_lbls[0]] = "oz_0"
            else:
                lines_e.append("I rem_z = z;")
                for ax in range(len(out_lbls) - 1, 0, -1):
                    d_lit = _integer(shape[ax])
                    lines_e.append(f"const I qz_{ax} = rem_z / {d_lit};")
                    lines_e.append(f"const I oz_{ax} = rem_z - qz_{ax} * {d_lit};")
                    lines_e.append(f"rem_z = qz_{ax};")
                    coord_vars[out_lbls[ax]] = f"oz_{ax}"
                lines_e.append("const I oz_0 = rem_z;")
                coord_vars[out_lbls[0]] = "oz_0"
        op_lstrides: list[dict[str, int]] = []
        op_bases: list[str] = []
        for op_idx, (child_s, labels) in enumerate(zip(args, a["labels"], strict=True)):
            st = strides(plan.steps[child_s].node.spec.shape)
            lmap: dict[str, int] = {}
            for ax, lbl in enumerate(labels):
                lmap[lbl] = lmap.get(lbl, 0) + st[ax]
            op_lstrides.append(lmap)
            b_terms = []
            for lbl in out_lbls:
                s = lmap.get(lbl, 0)
                if s == 1:
                    b_terms.append(coord_vars[lbl])
                elif s > 1:
                    b_terms.append(f"{coord_vars[lbl]} * {_integer(s)}")
            if b_terms:
                lines_e.append(f"const I ob_{op_idx} = {' + '.join(b_terms)};")
                op_bases.append(f"ob_{op_idx}")
            else:
                op_bases.append("0LL")
        # Coalesce adjacent reduced labels whose strides are contiguous across all operands.
        red_groups: list[tuple[int, list[int]]] = []
        r_idx = 0
        while r_idx < len(reduced):
            end = r_idx
            while end + 1 < len(reduced):
                l_cur, l_nxt = reduced[end], reduced[end + 1]
                d_nxt = domains_e[l_nxt]
                if all(
                    op_lstrides[op_i].get(l_cur, 0)
                    == op_lstrides[op_i].get(l_nxt, 0) * d_nxt
                    for op_i in range(len(args))
                ):
                    end += 1
                else:
                    break
            g_ext = int(prod(domains_e[reduced[k]] for k in range(r_idx, end + 1)))
            g_strides = [
                op_lstrides[op_i].get(reduced[end], 0) for op_i in range(len(args))
            ]
            red_groups.append((g_ext, g_strides))
            r_idx = end + 1

        lines_e.append(f"{acc_ty} value = {accumulator.zero};")
        cur_offs = list(op_bases)

        def _emit_ein_red(level: int, ind: str) -> None:
            if level == len(red_groups):
                vals = [
                    read(child_s, cur_offs[op_idx], prefix)
                    for op_idx, child_s in enumerate(args)
                ]
                term = vals[0]
                for val in vals[1:]:
                    term = f"{mul}({term}, {val})"
                lines_e.append(
                    f"{ind}value = {acc_add}(value, {_convert(term, scalar, accumulator)});"
                )
                return
            g_ext, g_strides = red_groups[level]
            rvar = "r" if len(red_groups) == 1 else f"r_{level}"
            pragma = reduction_pragma.strip()
            if pragma and level == len(red_groups) - 1:
                lines_e.append(f"{ind}{pragma}")
            lines_e.append(
                f"{ind}for (I {rvar} = 0; {rvar} < {_integer(g_ext)}; ++{rvar}) {{"
            )
            saved = list(cur_offs)
            inner = ind + "    "
            for op_idx in range(len(args)):
                s = g_strides[op_idx]
                if s != 0:
                    term_s = rvar if s == 1 else f"{rvar} * {_integer(s)}"
                    expr_s = (
                        term_s
                        if cur_offs[op_idx] == "0LL"
                        else f"{cur_offs[op_idx]} + {term_s}"
                    )
                    if level + 1 < len(red_groups):
                        v = f"ro_{op_idx}_{level}"
                        lines_e.append(f"{inner}const I {v} = {expr_s};")
                        cur_offs[op_idx] = v
                    else:
                        cur_offs[op_idx] = expr_s
            _emit_ein_red(level + 1, inner)
            cur_offs[:] = saved
            lines_e.append(f"{ind}}}")

        _emit_ein_red(0, "")
        narrowed = _convert(f"finite(value, error, {i})", accumulator, scalar)
        scaled = _scale_expr(narrowed, tuple(a["coefficient"]), scalar)
        lines_e.append(f"return finite({scaled}, error, {i});")
        return "\n".join(lines_e)
    if node.op == "runtime_indexed_select":
        child, maps = args[0], args[1:]
        source_shape = plan.steps[child].node.spec.shape
        domain = c[0]
        selected = {}
        lines = []
        error_code = -(2 * len(plan.steps) + i + 1)
        for ordinal, (axis, mapping) in enumerate(zip(a["axes"], maps, strict=True)):
            variable = f"runtime_index_{ordinal}"
            lines.append(f"const I {variable} = {read(mapping, domain, prefix)};")
            lines.append(
                f"if ({variable} < 0 || {variable} >= {_integer(source_shape[axis])}) "
                f"{{ atomicCAS(error, 0, {error_code}); return {scalar.zero}; }}"
            )
            selected[axis] = variable
        coordinates = []
        output_axis = 1
        for axis in range(len(source_shape)):
            if axis in selected:
                coordinates.append(selected[axis])
            else:
                coordinates.append(c[output_axis])
                output_axis += 1
        lines.append(f"return {read(child, _flat(coordinates, source_shape), prefix)};")
        return "\n".join(lines)
    if node.op in ("runtime_cartesian_select", "runtime_cartesian_scatter_add"):
        child, maps = args[0], args[1:]
        source_shape = plan.steps[child].node.spec.shape
        select = node.op == "runtime_cartesian_select"
        coordinates = list(c)
        lines = [] if select else [f"{ty} value = {scalar.zero};"]
        error_code = -(2 * len(plan.steps) + i + 1)
        for ordinal, (axis, mapping) in enumerate(zip(a["axes"], maps, strict=True)):
            position = c[axis] if select else f"runtime_local_{ordinal}"
            if not select:
                lines.append(
                    f"for (I {position} = 0; {position} < {_integer(source_shape[axis])}; ++{position}) {{"
                )
            variable = f"runtime_index_{ordinal}"
            lines.append(f"const I {variable} = {read(mapping, position, prefix)};")
            extent = source_shape[axis] if select else shape[axis]
            lines.append(
                f"if ({variable} < 0 || {variable} >= {_integer(extent)}) "
                f"{{ atomicCAS(error, 0, {error_code}); return {scalar.zero}; }}"
            )
            coordinates[axis] = variable if select else position
            if not select:
                lines.append(f"if ({variable} == {c[axis]}) {{")
        contribution = read(child, _flat(coordinates, source_shape), prefix)
        if select:
            lines.append(f"return {contribution};")
        else:
            lines.append(f"value = {add}(value, {contribution});")
            lines.extend("}}" for _ in maps)
            lines.append(f"return finite(value, error, {i});")
        return "\n".join(lines)
    child = args[0]
    source_shape = plan.steps[child].node.spec.shape
    if node.op == "scatter_add":
        axis = a["axis"]
        if not source_shape[axis]:
            return f"return finite({scalar.zero}, error, {i});"
        positions = a["positions"]
        target = c[axis]
        if positions and positions == tuple(
            range(positions[0], positions[0] + len(positions))
        ):
            start, stop = positions[0], positions[0] + len(positions)
            source = list(c)
            source[axis] = f"(t - {_integer(start)})"
            return (
                f"const I t = {target};\n"
                f"if (t >= {_integer(start)} && t < {_integer(stop)}) {{\n"
                f"    return finite({add}({scalar.zero}, {read(child, _flat(source, source_shape), prefix)}), error, {i});\n"
                "}\n"
                f"return {scalar.zero};"
            )
        table = dict(plan.index_tables)[i]
        target_extent = shape[axis]
        source = list(c)
        source[axis] = "r"
        return (
            f"{ty} value = {scalar.zero};\n"
            f"const I* index = reinterpret_cast<const I*>(p + {table});\n"
            f"const I begin = index[{target}], end = index[{target} + 1];\n"
            f"{reduction_pragma}for (I q = begin; q < end; ++q) {{\n"
            f"    const I r = index[{target_extent + 1}LL + q];\n"
            f"    value = {add}(value, {read(child, _flat(source, source_shape), prefix)});\n"
            "}\n"
            f"return finite(value, error, {i});"
        )
    elif node.op == "segment_sum":
        table = dict(plan.index_tables)[i]
        axis = a["axis"]
        segment = c[axis]
        source = list(c)
        source[axis] = "r"
        return f"""{ty} value = {scalar.zero};
const I begin = reinterpret_cast<const I*>(p + {table})[{segment}];
const I end = reinterpret_cast<const I*>(p + {table})[{segment} + 1];
{reduction_pragma}for (I r = begin; r < end; ++r)
    value = {add}(value, {read(child, _flat(source, source_shape), prefix)});
return finite(value, error, {i});"""
    elif node.op == "reduce":
        if node.spec.size == 0:
            return f"return {scalar.zero};"
        red_axes = tuple(a["axes"])
        red_size = int(prod(source_shape[ax] for ax in red_axes))
        if red_size == 0:
            return f"return finite({_convert(accumulator.zero, accumulator, scalar)}, error, {i});"
        src_strides = strides(source_shape)
        red_set = set(red_axes)
        kept_axes = tuple(ax for ax in range(len(source_shape)) if ax not in red_set)
        use_u32_z = node.spec.size <= _U32_LIMIT
        lines_r: list[str] = []
        base_terms: list[str] = []
        if len(kept_axes) == 1:
            s = src_strides[kept_axes[0]]
            base_terms.append("z" if s == 1 else f"z * {_integer(s)}")
        elif kept_axes:
            coords_r = [""] * len(kept_axes)
            if use_u32_z:
                lines_r.append("unsigned int rem_z = static_cast<unsigned int>(z);")
                for k_idx in range(len(kept_axes) - 1, 0, -1):
                    d_lit = _uint(shape[k_idx])
                    lines_r.append(f"const unsigned int qz_{k_idx} = rem_z / {d_lit};")
                    lines_r.append(
                        f"const I oz_{k_idx} = static_cast<I>(rem_z - qz_{k_idx} * {d_lit});"
                    )
                    lines_r.append(f"rem_z = qz_{k_idx};")
                    coords_r[k_idx] = f"oz_{k_idx}"
                lines_r.append("const I oz_0 = static_cast<I>(rem_z);")
                coords_r[0] = "oz_0"
            else:
                lines_r.append("I rem_z = z;")
                for k_idx in range(len(kept_axes) - 1, 0, -1):
                    d_lit = _integer(shape[k_idx])
                    lines_r.append(f"const I qz_{k_idx} = rem_z / {d_lit};")
                    lines_r.append(
                        f"const I oz_{k_idx} = rem_z - qz_{k_idx} * {d_lit};"
                    )
                    lines_r.append(f"rem_z = qz_{k_idx};")
                    coords_r[k_idx] = f"oz_{k_idx}"
                lines_r.append("const I oz_0 = rem_z;")
                coords_r[0] = "oz_0"
            for k_idx, src_ax in enumerate(kept_axes):
                s = src_strides[src_ax]
                base_terms.append(
                    coords_r[k_idx] if s == 1 else f"{coords_r[k_idx]} * {_integer(s)}"
                )
        if base_terms:
            lines_r.append(f"const I src_base = {' + '.join(base_terms)};")
            cur_r_off = "src_base"
        else:
            cur_r_off = "0LL"
        # Coalesce adjacent contiguous reduced axes into flat single-loop spans.
        red_spans: list[tuple[int, int]] = []
        r_idx = 0
        while r_idx < len(red_axes):
            end = r_idx
            while (
                end + 1 < len(red_axes)
                and src_strides[red_axes[end]]
                == src_strides[red_axes[end + 1]] * source_shape[red_axes[end + 1]]
            ):
                end += 1
            span_ext = int(
                prod(source_shape[red_axes[k]] for k in range(r_idx, end + 1))
            )
            span_st = src_strides[red_axes[end]]
            red_spans.append((span_ext, span_st))
            r_idx = end + 1

        lines_r.append(f"{acc_ty} value = {accumulator.zero};")

        def _emit_red_loop(level: int, off_expr: str, ind: str) -> None:
            if level == len(red_spans):
                contrib = _convert(read(child, off_expr, prefix), scalar, accumulator)
                lines_r.append(f"{ind}value = {acc_add}(value, {contrib});")
                return
            span_ext, s = red_spans[level]
            rvar = "r" if len(red_spans) == 1 else f"r_{level}"
            pragma = reduction_pragma.strip()
            if pragma and level == len(red_spans) - 1:
                lines_r.append(f"{ind}{pragma}")
            lines_r.append(
                f"{ind}for (I {rvar} = 0; {rvar} < {_integer(span_ext)}; ++{rvar}) {{"
            )
            term_s = rvar if s == 1 else f"{rvar} * {_integer(s)}"
            next_expr = term_s if off_expr == "0LL" else f"{off_expr} + {term_s}"
            inner = ind + "    "
            if level + 1 < len(red_spans):
                v = f"ro_{level}"
                lines_r.append(f"{inner}const I {v} = {next_expr};")
                _emit_red_loop(level + 1, v, inner)
            else:
                _emit_red_loop(level + 1, next_expr, inner)
            lines_r.append(f"{ind}}}")

        _emit_red_loop(0, cur_r_off, "")
        result = _convert("value", accumulator, scalar)
        lines_r.append(f"return finite({result}, error, {i});")
        return "\n".join(lines_r)
    else:
        raise ValueError(f"unsupported CUDA primitive: {node.op}")
    return f"return {read(child, index, prefix)};"


def _arithmetic_error_expression(plan: typing.Any, legacy: typing.Any) -> typing.Any:
    """Extend diagnostics only for new graphs; keep legacy emitted bytes intact.

    Zero is success, +[1,n] is nonfinite, -[1,n] is division by zero,
    -[n+1,2n] is a scalar-domain error, and runtime index failures occupy a
    separate range below -2n. The planner bounds the integer diagnostic range.
    """
    transcendental = any(s.node.op in TRANSCENDENTALS for s in plan.steps)
    runtime_indexed = any(
        s.node.op
        in (
            "runtime_indexed_select",
            "runtime_indexed_scatter_add",
            "runtime_indexed_max",
            "runtime_cartesian_select",
            "runtime_cartesian_scatter_add",
        )
        for s in plan.steps
    )
    if not transcendental and not runtime_indexed:
        return legacy
    n = len(plan.steps)
    expression = legacy
    if transcendental:
        expression = (
            f"(arithmetic_error < -{n} ? "
            'std::string("tensor transcendental domain error at step ") + '
            f"std::to_string(-arithmetic_error - {n} - 1) : ({legacy}))"
        )
    if runtime_indexed:
        expression = (
            f"(arithmetic_error < -{2 * n} ? "
            'std::string("tensor runtime index out of bounds at step ") + '
            f"std::to_string(-arithmetic_error - {2 * n} - 1) : ({expression}))"
        )
    return expression


def _group_map_split(g: typing.Any, labels: typing.Any) -> tuple[str, str]:
    """Split a GEMM operand index into a loop-invariant batch offset and inner tile offset.

    Coalesces contiguous axes within each label group and uses 32-bit unsigned
    coordinate decodes whenever the group's flattened extent fits in ``_U32_LIMIT``.
    """
    shape = tuple(g.extents[label] for label in labels)
    st = strides(shape)
    lmap: dict[typing.Any, int] = {}
    for label, stride in zip(labels, st, strict=True):
        lmap[label] = lmap.get(label, 0) + stride

    b_shape = tuple(g.extents[label] for label in g.batch_labels)
    b_strides = tuple(lmap.get(label, 0) for label in g.batch_labels)
    batch_expr = (
        _coalesced_reduction_offset(
            "batch", b_shape, b_strides, use_u32_r=prod(b_shape) <= _U32_LIMIT
        )
        or "0LL"
    )

    inner_terms: list[str] = []
    for group, var_name in (
        (g.m_labels, "row"),
        (g.n_labels, "column"),
        (g.k_labels, "reduction"),
    ):
        if not group:
            continue
        g_shape = tuple(g.extents[label] for label in group)
        g_strides = tuple(lmap.get(label, 0) for label in group)
        term = _coalesced_reduction_offset(
            var_name, g_shape, g_strides, use_u32_r=prod(g_shape) <= _U32_LIMIT
        )
        if term:
            inner_terms.append(term)
    return batch_expr, " + ".join(inner_terms) or "0LL"


def _packing_kernels(
    plan: typing.Any, i: typing.Any, prefix: typing.Any = ""
) -> typing.Any:
    step = plan.steps[i]
    g = gemm_contract(step.node)
    if g is None:
        raise ValueError("packing requires a GEMM contract")
    scalar = scalar_type(step.node.spec.dtype)
    ty = scalar.ctype
    width = plan.schedule.staging_width
    batch_a, inner_a = _group_map_split(g, g.a_labels)
    batch_b, inner_b = _group_map_split(g, g.b_labels)
    batch_c, inner_c = _group_map_split(g, g.output_labels)
    idx_a = inner_a if batch_a == "0LL" else f"batch_a + ({inner_a})"
    idx_b = inner_b if batch_b == "0LL" else f"batch_b + ({inner_b})"
    idx_c = inner_c if batch_c == "0LL" else f"batch_c + ({inner_c})"
    hoist_pack = "".join(
        [
            f"    const I batch_a = {batch_a};\n" if batch_a != "0LL" else "",
            f"    const I batch_b = {batch_b};\n" if batch_b != "0LL" else "",
        ]
    )
    hoist_scatter = f"    const I batch_c = {batch_c};\n" if batch_c != "0LL" else ""
    mt = min(plan.schedule.tile_m, g.m)
    nt = min(plan.schedule.tile_n, g.n)
    kt = min(plan.schedule.tile_k, g.k)
    use_u32_pack = (mt * kt + kt * nt) <= _U32_LIMIT
    use_u32_scatter = (mt * nt) <= _U32_LIMIT
    if use_u32_pack:
        row_red = (
            "const unsigned int zu = static_cast<unsigned int>(z);\n"
            "            const unsigned int tku = static_cast<unsigned int>(tk);\n"
            "            const unsigned int q_row = zu / tku;\n"
            "            const I row = m0 + static_cast<I>(q_row), "
            "reduction = k0 + static_cast<I>(zu - q_row * tku);"
        )
        col_red = (
            "const unsigned int qu = static_cast<unsigned int>(q);\n"
            "            const unsigned int tnu = static_cast<unsigned int>(tn);\n"
            "            const unsigned int q_red = qu / tnu;\n"
            "            const I column = n0 + static_cast<I>(qu - q_red * tnu), "
            "reduction = k0 + static_cast<I>(q_red);"
        )
    else:
        row_red = "I row = m0 + z/tk, reduction = k0 + z%tk;"
        col_red = "I column = n0 + q%tn, reduction = k0 + q/tn;"
    if use_u32_scatter:
        row_col = (
            "const unsigned int zu = static_cast<unsigned int>(z);\n"
            "        const unsigned int tnu = static_cast<unsigned int>(tn);\n"
            "        const unsigned int q_row = zu / tnu;\n"
            "        const I row = m0 + static_cast<I>(q_row), "
            "column = n0 + static_cast<I>(zu - q_row * tnu);"
        )
    else:
        row_col = "I row = m0 + z/tn, column = n0 + z%tn;"
    scaled_c = _scale_expr(
        f"finite(c[z], error, {i})", tuple(step.node.attrs["coefficient"]), scalar
    )
    scatter_dst = _physical_index(step.layout, idx_c)
    if width == 1:
        return f"""
__global__ void {_name(prefix, f"pack_{i}")}(const unsigned char* p, {ty}* a, {ty}* b, int* error,
                        I batch, I m0, I n0, I k0, I tm, I tn, I tk) {{
{hoist_pack}    const I a_elems = tm*tk;
    const I total = a_elems + tk*tn;
    for (I z = I(blockIdx.x) * blockDim.x + threadIdx.x; z < total;
         z += I(blockDim.x) * gridDim.x) {{
        if (z < a_elems) {{
            {row_red}
            a[z] = {_read(step.inputs[0], idx_a, prefix)};
        }} else {{
            I q = z - a_elems;
            {col_red}
            b[q] = {_read(step.inputs[1], idx_b, prefix)};
        }}
    }}
}}
__global__ void {_name(prefix, f"scatter_{i}")}(unsigned char* p, const {ty}* c, int* error,
                           I batch, I m0, I n0, I tm, I tn) {{
{hoist_scatter}    const I total = tm*tn;
    for (I z = I(blockIdx.x) * blockDim.x + threadIdx.x; z < total;
         z += I(blockDim.x) * gridDim.x) {{
        {row_col}
        reinterpret_cast<{ty}*>(p + {step.offset})[{scatter_dst}] =
            finite({scaled_c}, error, {i});
    }}
}}
"""
    return f"""
__global__ void {_name(prefix, f"pack_{i}")}(const unsigned char* p, {ty}* a, {ty}* b, int* error,
                        I batch, I m0, I n0, I k0, I tm, I tn, I tk) {{
{hoist_pack}    const I a_elems = tm*tk;
    const I total = a_elems + tk*tn;
    for (I base = (I(blockIdx.x) * blockDim.x + threadIdx.x) * {width}LL;
         base < total; base += I(blockDim.x) * gridDim.x * {width}LL) {{
#pragma unroll {width}
        for (int lane = 0; lane < {width}; ++lane) {{
            I z = base + lane;
            if (z >= total) break;
            if (z < a_elems) {{
                {row_red}
                a[z] = {_read(step.inputs[0], idx_a, prefix)};
            }} else {{
                I q = z - a_elems;
                {col_red}
                b[q] = {_read(step.inputs[1], idx_b, prefix)};
            }}
        }}
    }}
}}
__global__ void {_name(prefix, f"scatter_{i}")}(unsigned char* p, const {ty}* c, int* error,
                           I batch, I m0, I n0, I tm, I tn) {{
{hoist_scatter}    const I total = tm*tn;
    for (I base = (I(blockIdx.x) * blockDim.x + threadIdx.x) * {width}LL;
         base < total; base += I(blockDim.x) * gridDim.x * {width}LL) {{
#pragma unroll {width}
        for (int lane = 0; lane < {width}; ++lane) {{
            I z = base + lane;
            if (z >= total) break;
            {row_col}
            reinterpret_cast<{ty}*>(p + {step.offset})[{scatter_dst}] =
                finite({scaled_c}, error, {i});
        }}
    }}
}}
"""


def _cooperative_reduce(plan: typing.Any, i: int) -> bool:
    """Whether this step uses either cooperative reduction provider."""

    return cooperative_reduction_provider(plan, i) is not None


def _cooperative_reduction_expression(
    plan: typing.Any,
    i: int,
    prefix: typing.Any = "",
    *,
    read: typing.Callable = _read,
) -> tuple[str, int, str]:
    """Return contribution, extent and checked output for one block reduction."""

    step = plan.steps[i]
    node = step.node
    scalar = scalar_type(node.spec.dtype)
    accumulator = scalar_type(_value_precision(plan, i).accumulation_dtype)
    if node.op == "reduce":
        source_index, reduction_size = _reduce_source_index(node)
        contribution = _convert(
            read(step.inputs[0], source_index, prefix), scalar, accumulator
        )
        result = _convert("value", accumulator, scalar)
        return contribution, reduction_size, f"finite({result}, error, {i})"
    if node.op == "einsum":
        term, reduction_size = _einsum_reduction_term(plan, i, prefix, read=read)
        contribution = _convert(term, scalar, accumulator)
        narrowed = _convert(f"finite(value, error, {i})", accumulator, scalar)
        scaled = (
            f"{scalar.intrinsic('mul')}("
            f"{narrowed}, {scalar.literal(node.attrs['coefficient'])})"
        )
        return contribution, reduction_size, f"finite({scaled}, error, {i})"
    raise ValueError("cooperative reduction requires a reduce or einsum step")


def _coalesced_reduction_offset(
    r_expr: str,
    red_shape: tuple[int, ...],
    op_strides: tuple[int, ...],
    *,
    use_u32_r: bool,
) -> str:
    """Coalesce contiguous reduced axes so ``sum(c_m * S_m)`` uses minimal divisions.

    For any contiguous span ``[a..b]`` where ``S_m == S_{m+1} * D_{m+1}`` across
    the span, ``sum_{m=a}^b c_m * S_m == S_b * ((r / prod(D_{b+1:})) % prod(D_{a..b}))``.
    When an entire reduction is contiguous in an operand (e.g. full reductions or
    trailing-axis einsum contractions), this collapses to ``r`` or ``r * S_{k-1}``
    with zero divisions and zero modulos.
    """
    k = len(red_shape)
    if k == 0 or all(s == 0 for s in op_strides) or any(d <= 0 for d in red_shape):
        return ""
    # Group adjacent non-zero-stride axes that satisfy S_m == S_{m+1} * D_{m+1}.
    terms: list[str] = []
    idx = 0
    r_var = f"static_cast<unsigned int>({r_expr})" if use_u32_r else f"({r_expr})"
    while idx < k:
        if op_strides[idx] == 0:
            idx += 1
            continue
        end = idx
        while (
            end + 1 < k
            and op_strides[end + 1] != 0
            and op_strides[end] == op_strides[end + 1] * red_shape[end + 1]
        ):
            end += 1
        span_extent = int(prod(red_shape[idx : end + 1]))
        tail_stride = int(prod(red_shape[end + 1 :]))
        base_stride = op_strides[end]
        if idx == 0 and end == k - 1:
            coord_expr = f"({r_expr})"
        elif use_u32_r:
            if idx == 0:
                c_u32 = (
                    r_var if tail_stride == 1 else f"({r_var} / {_uint(tail_stride)})"
                )
            elif tail_stride == 1:
                c_u32 = f"({r_var} % {_uint(span_extent)})"
            else:
                c_u32 = f"(({r_var} / {_uint(tail_stride)}) % {_uint(span_extent)})"
            coord_expr = f"static_cast<I>({c_u32})"
        else:
            if idx == 0:
                coord_expr = (
                    f"({r_expr})"
                    if tail_stride == 1
                    else f"(({r_expr}) / {_integer(tail_stride)})"
                )
            elif tail_stride == 1:
                coord_expr = f"(({r_expr}) % {_integer(span_extent)})"
            else:
                coord_expr = f"((({r_expr}) / {_integer(tail_stride)}) % {_integer(span_extent)})"
        terms.append(
            coord_expr
            if base_stride == 1
            else f"{coord_expr} * {_integer(base_stride)}"
        )
        idx = end + 1
    return " + ".join(terms)


def _cooperative_hoisted_parts(
    plan: typing.Any, i: int, prefix: typing.Any = ""
) -> tuple[list[str], typing.Callable[[str], str], int, str]:
    """Hoist z-dependent coordinate decodes and strides outside cooperative reduction loops.

    Returns ``(hoist_lines, contrib_for_r, reduction_size, result_expr)`` where
    ``contrib_for_r(r_expr)`` produces the scalar contribution in the
    accumulation dtype for a given reduction index expression ``r_expr``.
    """
    step = plan.steps[i]
    node = step.node
    shape = node.spec.shape
    scalar = scalar_type(node.spec.dtype)
    accumulator = scalar_type(_value_precision(plan, i).accumulation_dtype)
    use_u32_z = node.spec.size <= _U32_LIMIT
    hoist: list[str] = []

    if node.op == "reduce":
        child = step.inputs[0]
        src_shape = plan.steps[child].node.spec.shape
        src_strides = strides(src_shape)
        red_axes = tuple(node.attrs["axes"])
        red_shape = tuple(src_shape[ax] for ax in red_axes)
        red_size = int(prod(red_shape))
        red_set = set(red_axes)
        kept_axes = tuple(ax for ax in range(len(src_shape)) if ax not in red_set)
        base_terms: list[str] = []
        if len(kept_axes) == 1:
            s = src_strides[kept_axes[0]]
            base_terms.append("z" if s == 1 else f"z * {_integer(s)}")
        elif kept_axes:
            coords_k = [""] * len(kept_axes)
            if use_u32_z:
                hoist.append("unsigned int rem_z = static_cast<unsigned int>(z);")
                for k_idx in range(len(kept_axes) - 1, 0, -1):
                    d_lit = _uint(max(1, shape[k_idx]))
                    hoist.append(f"const unsigned int qz_{k_idx} = rem_z / {d_lit};")
                    hoist.append(
                        f"const I oz_{k_idx} = static_cast<I>(rem_z - qz_{k_idx} * {d_lit});"
                    )
                    hoist.append(f"rem_z = qz_{k_idx};")
                    coords_k[k_idx] = f"oz_{k_idx}"
                hoist.append("const I oz_0 = static_cast<I>(rem_z);")
                coords_k[0] = "oz_0"
            else:
                hoist.append("I rem_z = z;")
                for k_idx in range(len(kept_axes) - 1, 0, -1):
                    d_lit = _integer(max(1, shape[k_idx]))
                    hoist.append(f"const I qz_{k_idx} = rem_z / {d_lit};")
                    hoist.append(f"const I oz_{k_idx} = rem_z - qz_{k_idx} * {d_lit};")
                    hoist.append(f"rem_z = qz_{k_idx};")
                    coords_k[k_idx] = f"oz_{k_idx}"
                hoist.append("const I oz_0 = rem_z;")
                coords_k[0] = "oz_0"
            for k_idx, src_ax in enumerate(kept_axes):
                s = src_strides[src_ax]
                base_terms.append(
                    coords_k[k_idx] if s == 1 else f"{coords_k[k_idx]} * {_integer(s)}"
                )
        if base_terms:
            hoist.append(f"const I src_base = {' + '.join(base_terms)};")
            base_name = "src_base"
        else:
            base_name = "0LL"
        use_u32_r = red_size <= _U32_LIMIT
        red_op_strides = tuple(src_strides[ax] for ax in red_axes)

        def _reduce_contrib(r_expr: str) -> str:
            r_term = (
                _coalesced_reduction_offset(
                    r_expr, red_shape, red_op_strides, use_u32_r=use_u32_r
                )
                or "0LL"
            )
            idx = r_term if base_name == "0LL" else f"{base_name} + {r_term}"
            return _convert(_read(child, idx, prefix), scalar, accumulator)

        result = _convert("value", accumulator, scalar)
        return hoist, _reduce_contrib, red_size, f"finite({result}, error, {i})"

    if node.op == "einsum":
        domains: dict[typing.Any, int] = {}
        for child_n, labels in zip(node.inputs, node.attrs["labels"], strict=True):
            domains.update(zip(labels, child_n.spec.shape, strict=True))
        out_lbls = tuple(node.attrs["output"])
        reduced = tuple(lbl for lbl in sorted(domains) if lbl not in out_lbls)
        red_shape = tuple(domains[lbl] for lbl in reduced)
        red_size = int(prod(red_shape))
        coord_vars: dict[typing.Any, str] = {}
        if len(out_lbls) == 1:
            coord_vars[out_lbls[0]] = "z"
        elif out_lbls:
            if use_u32_z:
                hoist.append("unsigned int rem_z = static_cast<unsigned int>(z);")
                for ax in range(len(out_lbls) - 1, 0, -1):
                    d_lit = _uint(max(1, shape[ax]))
                    hoist.append(f"const unsigned int qz_{ax} = rem_z / {d_lit};")
                    hoist.append(
                        f"const I oz_{ax} = static_cast<I>(rem_z - qz_{ax} * {d_lit});"
                    )
                    hoist.append(f"rem_z = qz_{ax};")
                    coord_vars[out_lbls[ax]] = f"oz_{ax}"
                hoist.append("const I oz_0 = static_cast<I>(rem_z);")
                coord_vars[out_lbls[0]] = "oz_0"
            else:
                hoist.append("I rem_z = z;")
                for ax in range(len(out_lbls) - 1, 0, -1):
                    d_lit = _integer(max(1, shape[ax]))
                    hoist.append(f"const I qz_{ax} = rem_z / {d_lit};")
                    hoist.append(f"const I oz_{ax} = rem_z - qz_{ax} * {d_lit};")
                    hoist.append(f"rem_z = qz_{ax};")
                    coord_vars[out_lbls[ax]] = f"oz_{ax}"
                hoist.append("const I oz_0 = rem_z;")
                coord_vars[out_lbls[0]] = "oz_0"
        op_lstrides: list[dict[typing.Any, int]] = []
        op_bases: list[str] = []
        for op_idx, (child_s, labels) in enumerate(
            zip(step.inputs, node.attrs["labels"], strict=True)
        ):
            st = strides(plan.steps[child_s].node.spec.shape)
            lmap: dict[typing.Any, int] = {}
            for ax, lbl in enumerate(labels):
                lmap[lbl] = lmap.get(lbl, 0) + st[ax]
            op_lstrides.append(lmap)
            b_terms = []
            for lbl in out_lbls:
                s = lmap.get(lbl, 0)
                if s == 1:
                    b_terms.append(coord_vars[lbl])
                elif s > 1:
                    b_terms.append(f"{coord_vars[lbl]} * {_integer(s)}")
            if b_terms:
                hoist.append(f"const I ob_{op_idx} = {' + '.join(b_terms)};")
                op_bases.append(f"ob_{op_idx}")
            else:
                op_bases.append("0LL")
        mul = scalar.intrinsic("mul")
        use_u32_r = red_size <= _U32_LIMIT
        op_red_strides = [
            tuple(op_lstrides[op_idx].get(lbl, 0) for lbl in reduced)
            for op_idx in range(len(step.inputs))
        ]

        def _einsum_contrib(r_expr: str) -> str:
            vals = []
            for op_idx, child_s in enumerate(step.inputs):
                r_part = _coalesced_reduction_offset(
                    r_expr, red_shape, op_red_strides[op_idx], use_u32_r=use_u32_r
                )
                base_s = op_bases[op_idx]
                if not r_part:
                    idx = base_s
                elif base_s == "0LL":
                    idx = r_part
                else:
                    idx = f"{base_s} + {r_part}"
                vals.append(_read(child_s, idx, prefix))
            term = vals[0]
            for val in vals[1:]:
                term = f"{mul}({term}, {val})"
            return _convert(term, scalar, accumulator)

        narrowed = _convert(f"finite(value, error, {i})", accumulator, scalar)
        scaled = _scale_expr(narrowed, tuple(node.attrs["coefficient"]), scalar)
        return hoist, _einsum_contrib, red_size, f"finite({scaled}, error, {i})"

    raise ValueError("cooperative reduction requires a reduce or einsum step")


def _emit_coop_r_loop(
    contrib_for_r: typing.Callable[[str], str],
    reduction_size: int,
    accumulator: typing.Any,
    reduction_unroll: int,
) -> str:
    """Emit the per-thread reduction loop with bit-exact 4x MLP unrolling for large extents."""
    acc_ty = accumulator.ctype
    acc_add = accumulator.intrinsic("add")
    if reduction_unroll == 1 and reduction_size >= 1024:
        return (
            "        I r = threadIdx.x;\n"
            "        const I r_step = static_cast<I>(blockDim.x);\n"
            "        const I r_step4 = r_step * 4LL;\n"
            f"        const I r_limit4 = {_integer(reduction_size)} - r_step * 3LL;\n"
            "        for (; r < r_limit4; r += r_step4) {\n"
            f"            const {acc_ty} e0 = {contrib_for_r('r')};\n"
            f"            const {acc_ty} e1 = {contrib_for_r('r + r_step')};\n"
            f"            const {acc_ty} e2 = {contrib_for_r('r + r_step * 2LL')};\n"
            f"            const {acc_ty} e3 = {contrib_for_r('r + r_step * 3LL')};\n"
            f"            value = {acc_add}(value, e0);\n"
            f"            value = {acc_add}(value, e1);\n"
            f"            value = {acc_add}(value, e2);\n"
            f"            value = {acc_add}(value, e3);\n"
            "        }\n"
            f"        for (; r < {_integer(reduction_size)}; r += r_step)\n"
            f"            value = {acc_add}(value, {contrib_for_r('r')});"
        )
    pragma = "" if reduction_unroll == 1 else f"#pragma unroll {reduction_unroll}\n"
    return (
        f"{pragma}        for (I r = threadIdx.x; r < {_integer(reduction_size)}; r += blockDim.x)\n"
        f"            value = {acc_add}(value, {contrib_for_r('r')});"
    )


def _generated_cooperative_reduce_kernel(
    plan: typing.Any, i: int, prefix: typing.Any = ""
) -> str:
    step = plan.steps[i]
    node = step.node
    scalar = scalar_type(node.spec.dtype)
    accumulator = scalar_type(_value_precision(plan, i).accumulation_dtype)
    acc_add = accumulator.intrinsic("add")
    hoist_lines, contrib_for_r, reduction_size, result = _cooperative_hoisted_parts(
        plan, i, prefix
    )
    threads = plan.schedule.threads
    warps = (threads + 31) // 32
    target = _physical_index(step.layout, "z")
    hoist_block = (
        "\n".join(f"        {line}" for line in hoist_lines) + "\n"
        if hoist_lines
        else ""
    )
    r_loop = _emit_coop_r_loop(
        contrib_for_r, reduction_size, accumulator, plan.schedule.reduction_unroll
    )
    tail_sync = "" if node.spec.size == 1 else "\n        __syncthreads();"
    if warps == 1:
        return f"""__global__ void {prefix}kernel_{i}(unsigned char* p, int* error) {{
    for (I z = I(blockIdx.x); z < {node.spec.size}LL; z += I(gridDim.x)) {{
{hoist_block}        {accumulator.ctype} value = {accumulator.zero};
{r_loop}
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            value = {acc_add}(value, __shfl_down_sync(0xffffffffu, value, offset));
        if (threadIdx.x == 0)
            reinterpret_cast<{scalar.ctype}*>(p + {step.offset})[{target}] = {result};
    }}
}}"""
    return f"""__global__ void {prefix}kernel_{i}(unsigned char* p, int* error) {{
    __shared__ {accumulator.ctype} partial[{warps}];
    for (I z = I(blockIdx.x); z < {node.spec.size}LL; z += I(gridDim.x)) {{
{hoist_block}        {accumulator.ctype} value = {accumulator.zero};
{r_loop}
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            value = {acc_add}(value, __shfl_down_sync(0xffffffffu, value, offset));
        const int lane = int(threadIdx.x) & 31;
        const int warp = int(threadIdx.x) >> 5;
        if (lane == 0) partial[warp] = value;
        __syncthreads();
        if (warp == 0) {{
            value = lane < {warps} ? partial[lane] : {accumulator.zero};
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1)
                value = {acc_add}(value, __shfl_down_sync(0xffffffffu, value, offset));
            if (lane == 0)
                reinterpret_cast<{scalar.ctype}*>(p + {step.offset})[{target}] = {result};
        }}{tail_sync}
    }}
}}"""


def _cub_cooperative_reduce_kernel(
    plan: typing.Any, i: int, prefix: typing.Any = ""
) -> str:
    step = plan.steps[i]
    node = step.node
    scalar = scalar_type(node.spec.dtype)
    accumulator = scalar_type(_value_precision(plan, i).accumulation_dtype)
    acc_add = accumulator.intrinsic("add")
    hoist_lines, contrib_for_r, reduction_size, result = _cooperative_hoisted_parts(
        plan, i, prefix
    )
    threads = plan.schedule.threads
    target = _physical_index(step.layout, "z")
    add_name = _name(prefix, f"cub_add_{i}")
    hoist_block = (
        "\n".join(f"        {line}" for line in hoist_lines) + "\n"
        if hoist_lines
        else ""
    )
    r_loop = _emit_coop_r_loop(
        contrib_for_r, reduction_size, accumulator, plan.schedule.reduction_unroll
    )
    tail_sync = "" if node.spec.size == 1 else "\n        __syncthreads();"
    return f"""struct {add_name} {{
    __device__ __forceinline__ {accumulator.ctype} operator()(
        {accumulator.ctype} a, {accumulator.ctype} b) const {{
        return {acc_add}(a, b);
    }}
}};
__global__ void {prefix}kernel_{i}(unsigned char* p, int* error) {{
    using BlockReduce = cub::BlockReduce<
        {accumulator.ctype}, {threads}, cub::BLOCK_REDUCE_WARP_REDUCTIONS>;
    using TempStorage = typename BlockReduce::TempStorage;
    __shared__ TempStorage temp_storage;
    for (I z = I(blockIdx.x); z < {node.spec.size}LL; z += I(gridDim.x)) {{
{hoist_block}        {accumulator.ctype} value = {accumulator.zero};
{r_loop}
        value = BlockReduce(temp_storage).Reduce(value, {add_name}{{}});
        if (threadIdx.x == 0)
            reinterpret_cast<{scalar.ctype}*>(p + {step.offset})[{target}] =
                {result};{tail_sync}
    }}
}}"""


def _cooperative_reduce_kernel(
    plan: typing.Any, i: int, prefix: typing.Any = ""
) -> str:
    provider = cooperative_reduction_provider(plan, i)
    if provider == "generated":
        return _generated_cooperative_reduce_kernel(plan, i, prefix)
    if provider == "cub":
        return _cub_cooperative_reduce_kernel(plan, i, prefix)
    raise ValueError("cooperative reduction kernel requested for an ordinary step")


def _shared_streamed_kernel(plan: TensorPlan, group: typing.Any, prefix: str) -> str:
    """Reuse proved producer values per (output, reduction) coordinate.

    Each sibling keeps the incumbent lane accumulation and warp-tree order.
    Only flat-index-preserving paths are inlined around cached values; opaque
    producers retain their original checked scalar evaluator.
    """
    shared = set(group.shared_virtual_steps)
    indices: dict[int, str] = {}

    def preserved(index: int) -> bool:
        return plan.steps[index].node.op in ELEMENTWISE or plan.steps[
            index
        ].node.op in ("cast", "reshape")

    # The graph is topological. Unrelated branches may be arbitrarily deep,
    # even though the paths actually inlined around a cache are bounded.
    reaches_shared: list[bool] = []
    for index, step in enumerate(plan.steps):
        reaches_shared.append(
            index in shared
            or (
                step.virtual
                and preserved(index)
                and any(reaches_shared[child] for child in step.inputs)
            )
        )

    def local_read(child: int, index: str, namespace: str = "") -> str:
        if child in shared:
            return f"shared_{child}"
        if reaches_shared[child]:
            ty = storage_ctype(plan.steps[child].node.spec.dtype)
            body = _value(plan, child, namespace, read=local_read)
            return f"([&](I z) -> {ty} {{ {body} }})({index})"
        return _read(child, index, namespace)

    def root_read(child: int, index: str, namespace: str = "") -> str:
        pending = [child]
        seen: set[int] = set()
        while pending:
            current = pending.pop()
            if current in seen or not reaches_shared[current]:
                continue
            seen.add(current)
            if current in shared:
                indices.setdefault(current, index)
            if plan.steps[current].virtual and preserved(current):
                pending.extend(plan.steps[current].inputs)
        return local_read(child, index, namespace)

    expressions = [
        _cooperative_reduction_expression(plan, index, prefix, read=root_read)
        for index in group.steps
    ]
    declarations = []
    for index in group.shared_virtual_steps:
        ty = storage_ctype(plan.steps[index].node.spec.dtype)
        body = _value(plan, index, prefix, read=local_read)
        declarations.append(
            f"const {ty} shared_{index} = ([&](I z) -> {ty} {{ {body} }})({indices[index]});"
        )
    accumulator = scalar_type(group.accumulation_dtype)
    scalar = scalar_type(group.dtype)
    add = accumulator.intrinsic("add")
    warps = (plan.schedule.threads + 31) // 32
    initializes, accumulates, reductions = [], [], []
    for ordinal, (index, (contribution, _, result)) in enumerate(
        zip(group.steps, expressions, strict=True)
    ):
        initializes.append(f"{accumulator.ctype} value_{ordinal} = {accumulator.zero};")
        accumulates.append(f"value_{ordinal} = {add}(value_{ordinal}, {contribution});")
        step = plan.steps[index]
        target = _physical_index(step.layout, "z")
        # Bind the existing checked publication expression to this sibling's
        # accumulator without editing its arithmetic or error boundaries.
        reductions.append(f"""{{
            {accumulator.ctype} value = value_{ordinal};
            for (int offset = 16; offset > 0; offset >>= 1)
                value = {add}(value, __shfl_down_sync(0xffffffffu, value, offset));
            if (lane == 0) partial[{ordinal}][warp] = value;
            __syncthreads();
            if (warp == 0) {{
                value = lane < {warps} ? partial[{ordinal}][lane] : {accumulator.zero};
                for (int offset = 16; offset > 0; offset >>= 1)
                    value = {add}(value, __shfl_down_sync(0xffffffffu, value, offset));
                if (lane == 0)
                    reinterpret_cast<{scalar.ctype}*>(p + {step.offset})[{target}] = {result};
            }}
            __syncthreads();
        }}""")
    pragma = (
        ""
        if plan.schedule.reduction_unroll == 1
        else (f"#pragma unroll {plan.schedule.reduction_unroll}\n")
    )
    return f"""__global__ void {prefix}shared_kernel_{group.steps[0]}(unsigned char* p, int* error) {{
    __shared__ {accumulator.ctype} partial[{len(group.steps)}][{warps}];
    const int lane = int(threadIdx.x) & 31;
    const int warp = int(threadIdx.x) >> 5;
    for (I z = I(blockIdx.x); z < {prod(group.output_shape)}LL; z += I(gridDim.x)) {{
        {" ".join(initializes)}
{pragma}        for (I r = threadIdx.x; r < {group.reduction_extent}LL; r += blockDim.x) {{
            {" ".join(declarations)}
            {" ".join(accumulates)}
        }}
        {" ".join(reductions)}
    }}
}}"""


def _runtime_indexed_scatter_kernels(
    plan: typing.Any, i: int, prefix: typing.Any = ""
) -> str:
    """Emit atomic scatter kernels for runtime_indexed_scatter_add and runtime_indexed_max."""
    step = plan.steps[i]
    node, a, args = step.node, step.node.attrs, step.inputs
    is_max = node.op == "runtime_indexed_max"
    source_step = args[1] if is_max else args[0]
    maps = args[2:] if is_max else args[1:]
    source_shape = plan.steps[source_step].node.spec.shape
    source_size = plan.steps[source_step].node.spec.size
    target_shape = node.spec.shape
    scalar = scalar_type(node.spec.dtype)
    ty = scalar.ctype
    c_src = [_coordinate("z", source_shape, axis) for axis in range(len(source_shape))]
    domain = c_src[0]
    error_code = -(2 * len(plan.steps) + i + 1)
    selected: dict[int, str] = {}
    body_lines: list[str] = []
    for ordinal, (axis, mapping) in enumerate(zip(a["axes"], maps, strict=True)):
        variable = f"runtime_index_{ordinal}"
        body_lines.append(f"const I {variable} = {_read(mapping, domain, prefix)};")
        body_lines.append(
            f"if ({variable} < 0 || {variable} >= {_integer(target_shape[axis])}) "
            f"{{ atomicCAS(error, 0, {error_code}); return; }}"
        )
        selected[axis] = variable
    target_coords: list[str] = []
    src_axis = 1
    for axis in range(len(target_shape)):
        if axis in selected:
            target_coords.append(selected[axis])
        else:
            target_coords.append(c_src[src_axis])
            src_axis += 1
    dst_logical = _flat(target_coords, target_shape)
    dst_phys = _physical_index(step.layout, "dst_logical")
    atomic_fn = "atomic_max_real" if is_max else "atomic_add_real"
    body_lines.append(f"const I dst_logical = {dst_logical};")
    body_lines.append(f"const I dst_phys = {dst_phys};")
    body_lines.append(f"const {ty} val = {_read(source_step, 'z', prefix)};")
    body_lines.append(
        f"{atomic_fn}(reinterpret_cast<{ty}*>(p + {step.offset}) + dst_phys, val);"
    )
    scatter_kernel = f"""__global__ void {prefix}kernel_{i}(unsigned char* p, int* error) {{
    for (I z = I(blockIdx.x) * blockDim.x + threadIdx.x; z < {source_size}LL;
         z += I(blockDim.x) * gridDim.x) {{
        {" ".join(body_lines)}
    }}
}}"""
    if not is_max:
        return scatter_kernel
    init_step = args[0]
    init_kernel = f"""__global__ void {prefix}init_kernel_{i}(unsigned char* p, int* error) {{
    for (I z = I(blockIdx.x) * blockDim.x + threadIdx.x; z < {node.spec.size}LL;
         z += I(blockDim.x) * gridDim.x) {{
        reinterpret_cast<{ty}*>(p + {step.offset})[z] = {_read(init_step, _logical_index(step.layout), prefix)};
    }}
}}"""
    return init_kernel + "\n" + scatter_kernel


def _launch(
    plan: typing.Any,
    i: typing.Any,
    prefix: typing.Any = "",
    *,
    stream_expr: str = "ctx.stream",
) -> typing.Any:
    step, threads = plan.steps[i], plan.schedule.threads
    node = step.node
    if step.virtual or node.op in ("input", "constant") or not node.spec.size:
        return ""
    for group in plan.executable_reduction_groups:
        if i in group.steps:
            if i != group.steps[0]:
                return ""
            return f"ctx.section(profile, metrics.kernel_ms, [&] {{ {prefix}shared_kernel_{i}<<<blocks({node.spec.size}LL, 1), {threads}, 0, {stream_expr}>>>(p, ctx.error); cuda_check(cudaGetLastError()); }});"
    ty = storage_ctype(node.spec.dtype)
    pointer = f"reinterpret_cast<{ty}*>(p + {step.offset})"
    if _cooperative_reduce(plan, i):
        return f"ctx.section(profile, metrics.kernel_ms, [&] {{ {prefix}kernel_{i}<<<blocks({node.spec.size}LL, 1), {threads}, 0, {stream_expr}>>>(p, ctx.error); cuda_check(cudaGetLastError()); }});"
    if step.gemm == "none":
        if node.op == "runtime_indexed_scatter_add":
            source_size = plan.steps[step.inputs[0]].node.spec.size
            parts_launch = [
                f"ctx.section(profile, metrics.kernel_ms, [&] {{ cuda_check(cudaMemsetAsync({pointer}, 0, {node.spec.size * node.spec.itemsize}ULL, {stream_expr})); }});"
            ]
            if source_size:
                parts_launch.append(
                    f"ctx.section(profile, metrics.kernel_ms, [&] {{ {prefix}kernel_{i}<<<blocks({source_size}LL, {threads}), {threads}, 0, {stream_expr}>>>(p, ctx.error); cuda_check(cudaGetLastError()); }});"
                )
                parts_launch.append(
                    f"ctx.section(profile, metrics.kernel_ms, [&] {{ check_finite<<<blocks({node.spec.size}LL, {threads}), {threads}, 0, {stream_expr}>>>({pointer}, {node.spec.size}LL, ctx.error, {i}); cuda_check(cudaGetLastError()); }});"
                )
            return "\n".join(parts_launch)
        if node.op == "runtime_indexed_max":
            source_size = plan.steps[step.inputs[1]].node.spec.size
            parts_launch = [
                f"ctx.section(profile, metrics.kernel_ms, [&] {{ {prefix}init_kernel_{i}<<<blocks({node.spec.size}LL, {threads}), {threads}, 0, {stream_expr}>>>(p, ctx.error); cuda_check(cudaGetLastError()); }});"
            ]
            if source_size:
                parts_launch.append(
                    f"ctx.section(profile, metrics.kernel_ms, [&] {{ {prefix}kernel_{i}<<<blocks({source_size}LL, {threads}), {threads}, 0, {stream_expr}>>>(p, ctx.error); cuda_check(cudaGetLastError()); }});"
                )
                parts_launch.append(
                    f"ctx.section(profile, metrics.kernel_ms, [&] {{ check_finite<<<blocks({node.spec.size}LL, {threads}), {threads}, 0, {stream_expr}>>>({pointer}, {node.spec.size}LL, ctx.error, {i}); cuda_check(cudaGetLastError()); }});"
                )
            return "\n".join(parts_launch)
        tiled_tr = _tiled_transpose_info(plan, i)
        if tiled_tr is not None:
            tr_batch, tr_m, tr_n = tiled_tr
            tile = _tiled_transpose_tile_size(tr_m, tr_n)
            total_tiles = (
                tr_batch * ((tr_m + tile - 1) // tile) * ((tr_n + tile - 1) // tile)
            )
            return f"ctx.section(profile, metrics.kernel_ms, [&] {{ {prefix}kernel_{i}<<<blocks({total_tiles}LL, 1), 256, 0, {stream_expr}>>>(p, ctx.error); cuda_check(cudaGetLastError()); }});"
        gen_tr = _general_transpose_plan(plan, i)
        if gen_tr is not None:
            tr_shape, tr_axes = gen_tr
            rank = len(tr_shape)
            out_of_src_last = tr_axes.index(rank - 1)
            n_in = int(tr_shape[out_of_src_last])
            n_out = int(tr_shape[-1])
            tile = _tiled_transpose_tile_size(n_in, n_out)
            other_dims = [
                int(tr_shape[ax]) for ax in range(rank - 1) if ax != out_of_src_last
            ]
            total_tiles = (
                (prod(other_dims) if other_dims else 1)
                * ((n_in + tile - 1) // tile)
                * ((n_out + tile - 1) // tile)
            )
            return f"ctx.section(profile, metrics.kernel_ms, [&] {{ {prefix}kernel_{i}<<<blocks({total_tiles}LL, 1), 256, 0, {stream_expr}>>>(p, ctx.error); cuda_check(cudaGetLastError()); }});"
        width = plan.schedule.elements_per_thread
        work_items = (node.spec.size + width - 1) // width
        return f"ctx.section(profile, metrics.kernel_ms, [&] {{ {prefix}kernel_{i}<<<blocks({work_items}LL, {threads}), {threads}, 0, {stream_expr}>>>(p, ctx.error); cuda_check(cudaGetLastError()); }});"
    scalar = scalar_type(node.spec.dtype)
    g = gemm_contract(node)
    if g is None:
        raise ValueError("GEMM step requires a valid contraction")
    if not g.k:
        return f"ctx.section(profile, metrics.kernel_ms, [&] {{ cuda_check(cudaMemsetAsync({pointer}, 0, {node.spec.size * node.spec.itemsize}ULL, ctx.stream)); }});"
    if step.gemm.startswith("direct-"):
        a, b = [
            f"reinterpret_cast<const {ty}*>(p + {plan.steps[c].offset})"
            for c in step.inputs
        ]
        ta, tb = step.gemm[-2:]
        if step.gemm.startswith("direct-swap-"):
            a, b = b, a
            m, n = g.n, g.m
        else:
            m, n = g.m, g.n
        coeff = tuple(node.attrs["coefficient"])
        if coeff == (1, 1):
            # Unit coefficient needs read-only finiteness validation without a
            # redundant global read-modify-write pass.
            post_gemm_check = f"    check_finite<<<blocks({node.spec.size}LL, {threads}), {threads}, 0, ctx.stream>>>({pointer}, {node.spec.size}LL, ctx.error, {i});"
        else:
            post_gemm_check = f"    check_scale<<<blocks({node.spec.size}LL, {threads}), {threads}, 0, ctx.stream>>>({pointer}, {node.spec.size}LL, {scalar.literal(coeff)}, ctx.error, {i});"
        return f"""
ctx.section(profile, metrics.library_ms, [&] {{
    gemm(ctx, '{ta}', '{tb}', {m}, {n}, {g.k}, {a}, {b}, {pointer},
         {m * g.k}LL, {g.k * n}LL, {m * n}LL, {g.batch}, {scalar.zero});
}});
ctx.section(profile, metrics.kernel_ms, [&] {{
{post_gemm_check}
    cuda_check(cudaGetLastError());
}});"""
    mt, nt, kt = [
        min(tile, size)
        for tile, size in zip(
            (plan.schedule.tile_m, plan.schedule.tile_n, plan.schedule.tile_k),
            (g.m, g.n, g.k),
            strict=True,
        )
    ]
    staging_width = plan.schedule.staging_width
    pack_work = (
        "tm*tk+tk*tn"
        if staging_width == 1
        else f"(tm*tk+tk*tn+{staging_width - 1}LL)/{staging_width}LL"
    )
    scatter_work = (
        "tm*tn"
        if staging_width == 1
        else f"(tm*tn+{staging_width - 1}LL)/{staging_width}LL"
    )
    return f"""{{
{ty}* a = reinterpret_cast<{ty}*>(p + {plan.arena_bytes});
{ty}* b = a + {mt * kt}LL;
{ty}* c = b + {kt * nt}LL;
for (I batch = 0; batch < {g.batch}LL; ++batch)
for (I m0 = 0; m0 < {g.m}LL; m0 += {mt}LL)
for (I n0 = 0; n0 < {g.n}LL; n0 += {nt}LL) {{
    I tm = std::min<I>({mt}, {g.m}LL-m0), tn = std::min<I>({nt}, {g.n}LL-n0);
    for (I k0 = 0; k0 < {g.k}LL; k0 += {kt}LL) {{
        I tk = std::min<I>({kt}, {g.k}LL-k0);
        ctx.section(profile, metrics.packing_ms, [&] {{
            {_name(prefix, f"pack_{i}")}<<<blocks({pack_work}, {threads}), {threads}, 0, ctx.stream>>>(p, a, b, ctx.error, batch, m0, n0, k0, tm, tn, tk);
            cuda_check(cudaGetLastError());
        }});
        ctx.section(profile, metrics.library_ms, [&] {{ gemm(ctx, 'N', 'N', int(tm), int(tn), int(tk), a, b, c, 0, 0, 0, 1, k0 == 0 ? {scalar.zero} : {scalar.one}); }});
    }}
    ctx.section(profile, metrics.packing_ms, [&] {{
        {_name(prefix, f"scatter_{i}")}<<<blocks({scatter_work}, {threads}), {threads}, 0, ctx.stream>>>(p, c, ctx.error, batch, m0, n0, tm, tn);
        cuda_check(cudaGetLastError());
    }});
}}
}}"""


def emit_cuda(
    plan: TensorPlan, symbol_prefix: str = "", *, embed_static_data: bool = True
) -> str:
    """Return standalone C++17 CUDA source with an optional symbol prefix.

    A prefix places the generated ABI in a unique namespace and prefixes all
    helper and entry-point names. The default keeps the original standalone
    ``tensor_*`` interface unchanged.
    """
    import re

    for step in plan.steps:
        if not step.virtual and (
            step.layout is None or step.layout.shape != step.node.spec.shape
        ):
            raise ValueError("materialized tensor layout must match its logical shape")
    for i in (*plan.inputs, *(index for _, index in plan.outputs)):
        step = plan.steps[i]
        layout = step.layout
        if step.virtual or layout is None or not layout.is_c_contiguous:
            raise ValueError("tensor ABI inputs and outputs must use logical C-order")

    if not isinstance(symbol_prefix, str) or (
        symbol_prefix
        and not re.fullmatch(r"[A-Za-z_]\w*", symbol_prefix, flags=re.ASCII)
    ):
        raise ValueError("symbol_prefix must be a valid C++ identifier")
    prefix = symbol_prefix
    namespace = f"namespace {_name(prefix, 'generated')} {{" if prefix else ""
    parts = ['#include "cuda_graph_context.cuh"']
    if any(
        cooperative_reduction_provider(plan, i) == "cub" for i in range(len(plan.steps))
    ):
        parts.append("#include <cub/block/block_reduce.cuh>")
    parts.append("using namespace generativeqc_tensor;")
    if namespace:
        parts.append(namespace)
    dtypes = sorted({step.node.spec.dtype for step in plan.steps})
    if "float32" in dtypes:
        parts.append(
            "#if defined(__CUDA_FTZ) && __CUDA_FTZ\n#error FP32 TensorIR requires --ftz=false\n#endif"
        )
    for dtype in dtypes:
        if any(
            s.node.op == "scaled_bilinear" and s.node.spec.dtype == dtype
            for s in plan.steps
        ):
            parts.append(emit_scaled_bilinear(prefix, dtype=dtype))
    initialize = []
    tables = dict(plan.index_tables)
    for i, step in enumerate(plan.steps):
        node = step.node
        scalar = (
            None
            if node.spec.dtype in ("int64", "bool")
            else scalar_type(node.spec.dtype)
        )
        ty = storage_ctype(node.spec.dtype)
        if embed_static_data and node.op == "constant" and node.spec.size:
            if node.spec.dtype == "bool":
                values = ", ".join(str(int(v)) for v in node.attrs["values"])
            elif scalar is not None:
                values = ", ".join(
                    scalar.literal(pair) for pair in node.attrs["values"]
                )
            else:
                raise ValueError(
                    "CUDA static constants require bool or floating scalar"
                )
            parts.append(f"static const {ty} {prefix}constant_{i}[] = {{{values}}};")
            initialize.append(
                f"cuda_check(cudaMemcpyAsync(ctx->arena + {step.offset}, {prefix}constant_{i}, {node.spec.size * node.spec.itemsize}ULL, cudaMemcpyHostToDevice, ctx->stream));"
            )
        table_values = _index_table_values(node)
        if embed_static_data and table_values:
            values = ", ".join(_integer(v) for v in table_values)
            parts.append(f"static const I {prefix}index_data_{i}[] = {{{values}}};")
            initialize.append(
                f"cuda_check(cudaMemcpyAsync(ctx->arena + {tables[i]}, {prefix}index_data_{i}, {len(table_values) * 8}ULL, cudaMemcpyHostToDevice, ctx->stream));"
            )
        body = (
            _value(plan, i, prefix)
            if step.virtual
            else f"return reinterpret_cast<const {ty}*>(p + {step.offset})[{_physical_index(step.layout)}];"
        )
        parts.append(
            f"__device__ inline {ty} {prefix}read_{i}(const unsigned char* p, I z, int* error) {{ {body} }}"
        )
        if not step.virtual and node.op not in ("input", "constant"):
            if step.gemm == "none":
                if node.op in ("runtime_indexed_scatter_add", "runtime_indexed_max"):
                    parts.append(_runtime_indexed_scatter_kernels(plan, i, prefix))
                    continue
                if _cooperative_reduce(plan, i):
                    parts.append(_cooperative_reduce_kernel(plan, i, prefix))
                    continue
                if _tiled_transpose_info(plan, i) is not None:
                    parts.append(_tiled_transpose_kernel(plan, i, prefix))
                    continue
                if _general_transpose_plan(plan, i) is not None:
                    parts.append(_general_transpose_kernel(plan, i, prefix))
                    continue
                width = plan.schedule.elements_per_thread
                if width == 1:
                    parts.append(f"""__device__ inline {ty} {prefix}evaluate_{i}(const unsigned char* p, I z, int* error) {{ {_value(plan, i, prefix)} }}
__global__ void {prefix}kernel_{i}(unsigned char* p, int* error) {{
    for (I z = I(blockIdx.x) * blockDim.x + threadIdx.x; z < {node.spec.size}LL;
         z += I(blockDim.x) * gridDim.x)
        reinterpret_cast<{ty}*>(p + {step.offset})[z] = {prefix}evaluate_{i}(p, {_logical_index(step.layout)}, error);
}}""")
                else:
                    parts.append(f"""__device__ inline {ty} {prefix}evaluate_{i}(const unsigned char* p, I z, int* error) {{ {_value(plan, i, prefix)} }}
__global__ void {prefix}kernel_{i}(unsigned char* p, int* error) {{
    for (I base = (I(blockIdx.x) * blockDim.x + threadIdx.x) * {width}LL;
         base < {node.spec.size}LL; base += I(blockDim.x) * gridDim.x * {width}LL) {{
#pragma unroll {width}
        for (int lane = 0; lane < {width}; ++lane) {{
            I z = base + lane;
            if (z >= {node.spec.size}LL) break;
            reinterpret_cast<{ty}*>(p + {step.offset})[z] = {prefix}evaluate_{i}(p, {_logical_index(step.layout)}, error);
        }}
    }}
}}""")
            elif step.gemm == "packed":
                parts.append(_packing_kernels(plan, i, prefix))
    for group in plan.executable_reduction_groups:
        parts.append(_shared_streamed_kernel(plan, group, prefix))
    copies_in = []
    for slot, i in enumerate(plan.inputs):
        step = plan.steps[i]
        if step.node.spec.size:
            copies_in.append(
                f'if (!inputs[{slot}]) throw std::runtime_error("null tensor input");\ncuda_check(cudaMemcpyAsync(p + {step.offset}, inputs[{slot}], {step.node.spec.size * step.node.spec.itemsize}ULL, cudaMemcpyHostToDevice, ctx.stream));'
            )
    copies_out = []
    for slot, (_, i) in enumerate(plan.outputs):
        step = plan.steps[i]
        if step.node.spec.size:
            copies_out.append(
                f'if (!outputs[{slot}]) throw std::runtime_error("null tensor output");\ncuda_check(cudaMemcpyAsync(outputs[{slot}], p + {step.offset}, {step.node.spec.size * step.node.spec.itemsize}ULL, cudaMemcpyDeviceToHost, ctx.stream));'
            )
    needs_blas = any(
        s.gemm != "none"
        and (g := gemm_contract(s.node)) is not None
        and g.k
        and s.node.spec.size
        for s in plan.steps
    )
    fp32_blas = any(
        s.gemm != "none" and s.node.spec.dtype == "float32" for s in plan.steps
    )
    math_mode = (
        "if (ctx->handle) blas_check(cublasSetMathMode(ctx->handle, CUBLAS_PEDANTIC_MATH));"
        if fp32_blas
        else ""
    )
    library_offset = plan.arena_bytes + plan.panel_bytes
    error_offset = (
        library_offset + plan.library_bytes + aligned(plan.reservations.total)
    )
    assert error_offset + ALIGNMENT == plan.allocation_bytes
    error_expression = _arithmetic_error_expression(
        plan,
        'std::string(arithmetic_error < 0 ? "tensor division by zero at step " : "non-finite tensor at step ") + std::to_string(std::abs(arithmetic_error)-1)',
    )
    external_slices = () if embed_static_data else static_data_slices(plan)
    external_static_bytes = sum(item[4] for item in external_slices)
    external_copies = " ".join(
        f"cuda_check(cudaMemcpyAsync(ctx.arena + {arena_offset}, bytes + {payload_offset}, {size_bytes}ULL, cudaMemcpyHostToDevice, ctx.stream));"
        for _, _, arena_offset, payload_offset, size_bytes in external_slices
    )
    static_abi = ""
    if not embed_static_data:
        static_abi = f"""
extern "C" size_t {_name(prefix, "tensor_static_bytes")}() {{ return {external_static_bytes}ULL; }}
extern "C" int {_name(prefix, "tensor_static_initialize")}(void* pointer, const void* data, size_t bytes_count,
                          char* error, size_t size) {{
    if (!pointer) {{ error_text(error, size, "null tensor plan"); return 1; }}
    auto& ctx = *static_cast<GraphContext*>(static_cast<Context*>(pointer));
    std::unique_lock<std::mutex> lock(ctx.mutex, std::try_to_lock);
    if (!lock.owns_lock()) {{ error_text(error, size, "tensor plan is already executing"); return 1; }}
    bool uploading = false;
    // Keep the owner device selected through failure-drain as well as upload;
    // restore the caller's previous device only after the catch has completed.
    generativeqc::runtime::CudaDeviceScope device_guard(ctx.device, std::nothrow);
    if (device_guard.status() != cudaSuccess) {{
        error_text(error, size, cudaGetErrorString(device_guard.status())); return 1;
    }}
    try {{
        ctx.check_device();
        if (ctx.static_ready)
            throw std::runtime_error("tensor static data is already initialized");
        if (bytes_count != {external_static_bytes}ULL)
            throw std::runtime_error("tensor static-data size mismatch");
        if (bytes_count && !data)
            throw std::runtime_error("null tensor static-data payload");
        const auto* bytes = static_cast<const unsigned char*>(data);
        uploading = true;
        {external_copies}
        cuda_check(cudaStreamSynchronize(ctx.stream));
        ctx.static_ready = true;
        return 0;
    }} catch (const std::exception& e) {{
        // A queued copy still borrows data even if a later submission failed.
        // Drain before the caller can release the bounded host payload.
        if (uploading) cudaStreamSynchronize(ctx.stream);
        error_text(error, size, e.what()); return 1;
    }}
}}
"""
    parts.append(f"""
extern "C" const char* {_name(prefix, "tensor_plan_identity")}() {{ return "{plan.identity}"; }}
extern "C" int {_name(prefix, "tensor_create")}(int device, void** result, char* error, size_t size) {{
    try {{
        if (!result) throw std::runtime_error("null plan output");
        *result = nullptr;
        auto ctx = std::make_unique<GraphContext>();
        ctx->prepare(device, {plan.target.compute_capability_major}, {plan.target.compute_capability_minor},
                     {plan.allocation_bytes}ULL, {error_offset}ULL, {library_offset}ULL,
                     {plan.library_bytes}ULL, {plan.provider_bytes}ULL, {"true" if needs_blas else "false"});
        generativeqc::runtime::CudaDeviceScope guard(device, cuda_check);
        {math_mode}
        {"ctx->static_ready = false;" if not embed_static_data else ""}
        {" ".join(initialize)}
        cuda_check(cudaStreamSynchronize(ctx->stream));
        *result = static_cast<Context*>(ctx.release());
        return 0;
    }} catch (const DeviceAllocationError& e) {{
        error_text(error, size, e.what()); return 2;
    }} catch (const std::bad_alloc& e) {{
        error_text(error, size, e.what()); return 3;
    }} catch (const std::exception& e) {{ error_text(error, size, e.what()); return 1; }}
}}
extern "C" void {_name(prefix, "tensor_destroy")}(void* pointer) {{ delete static_cast<GraphContext*>(static_cast<Context*>(pointer)); }}
{static_abi}
static int {_name(prefix, "tensor_run_impl")}(void* pointer, const void* const* inputs, void* const* outputs,
                          int profile, Metrics* result, generativeqc::runtime::GraphMetrics* graph_result,
                          char* graph_reason, size_t graph_reason_size, char* error, size_t size) {{
    if (!pointer) {{ error_text(error, size, "null tensor plan"); return 1; }}
    auto& ctx = *static_cast<GraphContext*>(static_cast<Context*>(pointer));
    std::unique_lock<std::mutex> lock(ctx.mutex, std::try_to_lock);
    if (!lock.owns_lock()) {{ error_text(error, size, "tensor plan is already executing"); return 1; }}
    // Selection outlives error cleanup, which may still own queued host copies.
    generativeqc::runtime::CudaDeviceScope device_guard(ctx.device, std::nothrow);
    if (device_guard.status() != cudaSuccess) {{
        error_text(error, size, cudaGetErrorString(device_guard.status())); return 1;
    }}
    try {{
        ctx.check_device();
        if (!ctx.static_ready) throw std::runtime_error("tensor static data is not initialized");
        if (!result || !inputs || !outputs) throw std::runtime_error("null tensor execution arguments");
        Metrics metrics;
        metrics.owned_device_bytes = ctx.metrics.owned_device_bytes;
        metrics.provider_retained_bytes = ctx.metrics.provider_retained_bytes;
        metrics.prepare_device_delta = ctx.metrics.prepare_device_delta;
        auto* p = ctx.arena;
        cuda_check(cudaEventRecord(ctx.begin, ctx.stream));
        ctx.section(profile, metrics.input_ms, [&] {{ {" ".join(copies_in)} }});
        ctx.submit_region(profile, [&] {{
            cuda_check(cudaMemsetAsync(ctx.error, 0, sizeof(int), ctx.stream));
            {" ".join(_launch(plan, i, prefix) for i in range(len(plan.steps)))}
        }});
        int arithmetic_error = 0;
        ctx.section(profile, metrics.output_ms, [&] {{
            {" ".join(copies_out)}
            cuda_check(cudaMemcpyAsync(&arithmetic_error, ctx.error, sizeof(int), cudaMemcpyDeviceToHost, ctx.stream));
        }});
        cuda_check(cudaEventRecord(ctx.end, ctx.stream));
        cuda_check(cudaEventSynchronize(ctx.end));
        float elapsed = 0;
        cuda_check(cudaEventElapsedTime(&elapsed, ctx.begin, ctx.end));
        metrics.device_ms = elapsed;
        metrics.observed_device_delta = std::max(ctx.metrics.prepare_device_delta, ctx.device_delta());
        *result = metrics;
        if (graph_result) *graph_result = ctx.graph.metrics;
        error_text(graph_reason, graph_reason_size, ctx.graph.reason.c_str());
        if (arithmetic_error)
            throw std::runtime_error({error_expression});
        return 0;
    }} catch (const std::exception& e) {{
        // Drain queued host transfers before Python may release their arrays.
        cudaStreamSynchronize(ctx.stream);
        error_text(error, size, e.what()); return 1;
    }}
}}
extern "C" int {_name(prefix, "tensor_run")}(void* pointer, const void* const* inputs, void* const* outputs,
                          int profile, Metrics* result, char* error, size_t size) {{
    return {_name(prefix, "tensor_run_impl")}(pointer, inputs, outputs, profile, result, nullptr, nullptr, 0, error, size);
}}
extern "C" int {_name(prefix, "tensor_run_graph")}(void* pointer, const void* const* inputs, void* const* outputs,
                          int profile, Metrics* result, generativeqc::runtime::GraphMetrics* graph_result,
                          char* reason, size_t reason_size, char* error, size_t size) {{
    return {_name(prefix, "tensor_run_impl")}(pointer, inputs, outputs, profile, result, graph_result, reason, reason_size, error, size);
}}
extern "C" int {_name(prefix, "tensor_graph_configure")}(void* pointer, int enabled, const char* identity,
                          char* error, size_t size) {{
    if (!pointer) {{ error_text(error, size, "null tensor plan"); return 1; }}
    auto& ctx = *static_cast<GraphContext*>(static_cast<Context*>(pointer));
    std::unique_lock<std::mutex> lock(ctx.mutex, std::try_to_lock);
    if (!lock.owns_lock()) {{ error_text(error, size, "tensor plan is already executing"); return 1; }}
    generativeqc::runtime::CudaDeviceScope device_guard(ctx.device, std::nothrow);
    if (device_guard.status() != cudaSuccess) {{
        error_text(error, size, cudaGetErrorString(device_guard.status())); return 1;
    }}
    try {{ ctx.configure_graph(enabled != 0, identity); return 0; }}
    catch (const std::exception& e) {{ error_text(error, size, e.what()); return 1; }}
}}
extern "C" int {_name(prefix, "tensor_probe")}(int device, char* result, size_t size) {{
    try {{
        generativeqc::runtime::CudaDeviceScope guard(device, cuda_check);
        cudaDeviceProp p{{}};
        cuda_check(cudaGetDeviceProperties(&p, device));
        int driver = 0, runtime = 0, major = 0, minor = 0, patch = 0;
        cuda_check(cudaDriverGetVersion(&driver));
        cuda_check(cudaRuntimeGetVersion(&runtime));
        blas_check(cublasGetProperty(MAJOR_VERSION, &major));
        blas_check(cublasGetProperty(MINOR_VERSION, &minor));
        blas_check(cublasGetProperty(PATCH_LEVEL, &patch));
        char uuid[33];
        for (int i = 0; i < 16; ++i) std::snprintf(uuid+2*i, 3, "%02x", static_cast<unsigned char>(p.uuid.bytes[i]));
        std::snprintf(result, size,
            "{{\\"uuid\\":\\"%s\\",\\"architecture\\":\\"sm_%d%d\\",\\"sm_count\\":%d,\\"driver\\":%d,\\"runtime\\":%d,\\"cublas\\":\\"%d.%d.%d\\"}}",
            uuid, p.major, p.minor, p.multiProcessorCount, driver, runtime, major, minor, patch);
        return 0;
    }} catch (const std::exception& e) {{ error_text(result, size, e.what()); return 1; }}
}}
""")
    if namespace:
        parts.append("}")
    return "\n\n".join(parts) + "\n"
