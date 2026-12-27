"""Dynamic-shape native CUDA code emission for TensorIR programs.

Lowers symbolic-extent TensorIR DAGs into CUDA kernels, stream-bound prepared
contraction calls, kernel-pooled launch helpers, and ordered batch accumulators
backed by a compiler-planned symbolic arena.
"""

from __future__ import annotations

import re
import typing
from dataclasses import replace
from hashlib import sha256

from .cuda_gemm import gemm_contract
from .iteration_reuse import IterationReusePlan, invariant_frontier
from .lowering import TensorLoweringAdapter
from .native_arena import analyze_native_copy_roundtrips
from .native_dynamic_common import (
    arena_plan,
    canonical_d2_consumer,
    default_input_access,
    device_size_expr,
    dim_expr,
    execution_nodes,
    fraction_literal,
    label_dims,
    occupied_pair_declaration,
    packed_direct_gemm,
    prepare_program_indices,
    resolve_output_fields,
    runtime_bound,
    runtime_constant,
    size_expr,
    uses_occupied_pairs,
    validate_dynamic_precision_schedule,
)
from .native_lowering import contraction_initializer
from .transpose_lowering import coalesce_symbolic_transpose

if typing.TYPE_CHECKING:
    from .program import Program


def emit_ordered_batch_accumulation(
    program: Program,
    name: str,
    state_type: str,
    output_type: str,
    batch_expression: str,
    fields: dict[str, str] | None = None,
    *,
    source_program: Program | None = None,
    element_offsets: dict[str, str] | None = None,
) -> tuple[str, str]:
    """Emit one fused consumer of typed Q-major outputs in their original order.

    This shared primal/adjoint lowering never builds a Q subtotal: every output
    lane starts from its retained accumulator, checks each individual addition,
    and visits Q in increasing order. Thus tile boundaries cannot regroup the
    reduction or hide overflow before a later cancelling contribution.
    Target extents and optional Q strides come solely from the supplied
    TensorIR. A separately typed source may use storage coordinates with an
    explicit element-offset mapping; their mathematical admission belongs to
    its compiler transform and native consumer, not this storage lowering.
    """
    fields = fields or {key: key for key in program.outputs}
    source_program = program if source_program is None else source_program
    # Enforce compiler-owned PrecisionSchedule contracts before emitting
    # ordered FP32 -> FP64 widening accumulation.
    validate_dynamic_precision_schedule(program)
    if source_program is not program:
        validate_dynamic_precision_schedule(source_program)
    element_offsets = {} if element_offsets is None else element_offsets
    if set(element_offsets) - set(fields):
        raise ValueError("ordered accumulation has an unknown output offset")
    sizes, device_sizes, strides, offsets = {}, {}, {}, {}
    for key, field in fields.items():
        spec = program.outputs[key].spec
        batched = bool(spec.indices and spec.indices[0].space.kind == "batch")
        if batched:
            spec = replace(spec, indices=spec.indices[1:], symmetries=())
        sizes[field], device_sizes[field] = size_expr(spec), device_size_expr(spec)
        source_spec = source_program.outputs[key].spec
        source_batched = bool(
            source_spec.indices and source_spec.indices[0].space.kind == "batch"
        )
        if source_batched:
            source_spec = replace(
                source_spec, indices=source_spec.indices[1:], symmetries=()
            )
        if (
            tuple(map(dim_expr, source_spec.indices))
            != tuple(map(dim_expr, spec.indices))
            and key not in element_offsets
        ):
            raise ValueError("ordered accumulation requires a storage-coordinate map")
        strides[field] = device_size_expr(source_spec) if source_batched else "0"
        offsets[field] = element_offsets.get(key, "x")
    targets = ", ".join("double* target_" + field for field in fields.values())
    declaration = (
        f"void accumulate_{name}_cuda({state_type}& s, {output_type} values, {targets})"
    )
    lines = [
        f"__global__ void accumulate_{name}_kernel({output_type} values,{targets},std::size_t o,std::size_t v,std::size_t q,int* error) {{",
        *(
            [occupied_pair_declaration(checked=False)]
            if uses_occupied_pairs(program) or uses_occupied_pairs(source_program)
            else []
        ),
        "  std::size_t limit=0;",
        *(f"  if ({size}>limit) limit={size};" for size in device_sizes.values()),
        "  for(std::size_t x=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;x<limit;x+=std::size_t(blockDim.x)*gridDim.x){",
    ]
    for field in fields.values():
        lines += [
            f"    if(x<{device_sizes[field]}){{",
            f"      double value=target_{field}[x];",
            f"      for(std::size_t Q=0;Q<q;++Q) value=generativeqc_tensor::finite(value+values.{field}[Q*({strides[field]})+{offsets[field]}],error,1);",
            f"      target_{field}[x]=value; }}",
        ]
    lines += [
        "  }",
        "}",
        declaration + " {",
        "  const auto o=s.o,v=s.v;",
        *(
            [occupied_pair_declaration(checked=True)]
            if uses_occupied_pairs(program)
            else []
        ),
        "  const auto count=std::max({" + ",".join(sizes.values()) + "});",
        f"  accumulate_{name}_kernel<<<generativeqc_tensor::blocks(count,256),256,0,s.stream>>>(values,"
        + ",".join("target_" + field for field in fields.values())
        + ",o,v,"
        + batch_expression
        + ",s.error);",
        "  generativeqc_tensor::cuda_check(cudaGetLastError());",
        "}",
    ]
    return declaration, "\n".join(lines)


def _float32_native_source(source: str) -> str:
    """Spell the uniform FP32 native schedule with round-to-nearest arithmetic.

    The caller supplies a typed FP32 TensorIR graph; this only selects C++
    scalar spellings, literals and CUDA intrinsics, never rewrites equations.
    Mixed-dtype programs are refused by the native emitter instead of relying
    on implicit pointer casts. FP64 schedules do not pass through this helper.
    """
    source = re.sub(r"\bdouble\b", "float", source)
    source = re.sub(r"\b__d(mul|add|sub|div)_rn\b", r"__f\1_rn", source)
    return re.sub(r"(?<![\w.])(\d+\.0)(?![\w.])", r"\1f", source)


def _is_unit_coeff(pair: typing.Sequence[int]) -> bool:
    """Return True when an exact rational `(num, den)` equals +1."""
    return pair[1] != 0 and pair[0] == pair[1]


def _is_neg_unit_coeff(pair: typing.Sequence[int]) -> bool:
    """Return True when an exact rational `(num, den)` equals -1."""
    return pair[1] != 0 and pair[0] == -pair[1]


def _dim_product_expr(dims: typing.Sequence[str]) -> str:
    """Return an unchecked device product expression over symbolic extent names."""
    if not dims:
        return "1"
    return "*".join(dims)


def _linear_offset_expr(
    terms: typing.Sequence[tuple[str, str]],
    *,
    base: str = "",
) -> str:
    """Assemble a minimal linear index expression from `(coord, stride)` terms."""
    parts: list[str] = []
    if base and base != "0":
        parts.append(base)
    for coord, stride in terms:
        if coord == "0":
            continue
        parts.append(coord if stride == "1" else f"{coord}*{stride}")
    return "+".join(parts) if parts else "0"


def _operand_strides(
    spec_dims: typing.Sequence[str],
    prefix: str,
    used_axes: typing.Collection[int],
    *,
    indent: str = "  ",
    index_type: str = "std::size_t",
) -> tuple[list[str], dict[int, str]]:
    """Build hoisted row-major stride declarations for only the referenced axes.

    Axes whose suffix product is 1 or a single dimension expression require no
    extra temporary; multi-factor suffix products are chained bottom-up so every
    emitted stride variable is referenced at least once.
    """
    rank = len(spec_dims)
    used = set(used_axes)
    decls: list[str] = []
    exprs: dict[int, str] = {}
    if not used or rank == 0:
        return decls, exprs
    min_used = min(used)
    # Build bottom-up only for multi-factor suffixes at or above min_used.
    last_declared_axis: int | None = None
    for axis in reversed(range(min_used, rank)):
        tail = spec_dims[axis + 1 :]
        if not tail:
            if axis in used:
                exprs[axis] = "1"
        elif len(tail) == 1:
            if axis in used:
                exprs[axis] = tail[0]
        elif axis in used:
            var = f"{prefix}_s{axis}"
            if last_declared_axis is not None:
                mid = spec_dims[axis + 1 : last_declared_axis + 1]
                rhs = "*".join((*mid, f"{prefix}_s{last_declared_axis}"))
            else:
                rhs = _dim_product_expr(tail)
            decls.append(f"{indent}const {index_type} {var}={rhs};")
            exprs[axis] = var
            last_declared_axis = axis
    return decls, exprs


def _emit_coord_decode(
    flat_expr: str,
    dims: typing.Sequence[str],
    var_names: typing.Sequence[str],
    used: typing.Collection[int],
    *,
    indent: str,
    tag: str = "",
    hoist_indent: str = "  ",
    index_type: str = "std::size_t",
) -> tuple[list[str], list[str]]:
    """Decode row-major coordinates with at most `(rank - 1)` integer divisions.

    Unused leading/trailing/interior axes are collapsed into single hoisted
    divisor products, and each active step uses a combined `q = rem / d;
    c = rem - q * d` pair instead of separate `%` and `/` operations.
    """
    rank = len(dims)
    used_sorted = sorted(set(used))
    if not used_sorted:
        return [], []
    if rank == 1:
        return [], [f"{indent}const {index_type} {var_names[0]}={flat_expr};"]

    first_used = used_sorted[0]
    last_used = used_sorted[-1]
    hoisted: list[str] = []

    if first_used == last_used:
        flat_arg = flat_expr if flat_expr.isidentifier() else f"({flat_expr})"
        axis = first_used
        tail = dims[axis + 1 :]
        if not tail:
            return [], [
                f"{indent}const {index_type} {var_names[axis]}={flat_arg}%{dims[axis]};"
            ]
        if len(tail) == 1:
            divisor = tail[0]
        else:
            divisor = f"{tag}tail_s"
            hoisted.append(
                f"{hoist_indent}const {index_type} {divisor}={_dim_product_expr(tail)};"
            )
        if axis == 0:
            return hoisted, [
                f"{indent}const {index_type} {var_names[0]}={flat_arg}/{divisor};"
            ]
        return hoisted, [
            f"{indent}const {index_type} {var_names[axis]}=({flat_arg}/{divisor})%{dims[axis]};"
        ]

    rem_var = f"{tag}rem"
    lines: list[str] = [f"{indent}{index_type} {rem_var}={flat_expr};"]
    if last_used < rank - 1:
        tail = dims[last_used + 1 :]
        if len(tail) == 1:
            lines.append(f"{indent}{rem_var}/={tail[0]};")
        else:
            div_var = f"{tag}tail_s"
            hoisted.append(
                f"{hoist_indent}const {index_type} {div_var}={_dim_product_expr(tail)};"
            )
            lines.append(f"{indent}{rem_var}/={div_var};")

    for idx in reversed(range(len(used_sorted))):
        axis = used_sorted[idx]
        if idx == 0:
            if axis == 0:
                lines.append(f"{indent}const {index_type} {var_names[0]}={rem_var};")
            else:
                lines.append(
                    f"{indent}const {index_type} {var_names[axis]}={rem_var}%{dims[axis]};"
                )
        else:
            prev_used = used_sorted[idx - 1]
            dim = dims[axis]
            q_var = f"{tag}q{axis}"
            lines.append(f"{indent}const {index_type} {q_var}={rem_var}/{dim};")
            lines.append(
                f"{indent}const {index_type} {var_names[axis]}={rem_var}-{q_var}*{dim};"
            )
            gap = dims[prev_used + 1 : axis]
            if not gap:
                lines.append(f"{indent}{rem_var}={q_var};")
            elif len(gap) == 1:
                lines.append(f"{indent}{rem_var}={q_var}/{gap[0]};")
            else:
                gap_var = f"{tag}gap_s{axis}"
                hoisted.append(
                    f"{hoist_indent}const {index_type} {gap_var}={_dim_product_expr(gap)};"
                )
                lines.append(f"{indent}{rem_var}={q_var}/{gap_var};")
    return hoisted, lines


def _contiguous_slice_pos(
    sub_labels: typing.Sequence[int],
    full_labels: typing.Sequence[int],
) -> int | None:
    """Return start index if `sub_labels` occurs contiguously in `full_labels`."""
    sub_len = len(sub_labels)
    if sub_len == 0 or sub_len > len(full_labels):
        return None
    sub_tuple = tuple(sub_labels)
    for start in range(len(full_labels) - sub_len + 1):
        if tuple(full_labels[start : start + sub_len]) == sub_tuple:
            return start
    return None


def _collapse_transpose_axes(
    out_dims: typing.Sequence[str],
    axes: typing.Sequence[int],
) -> tuple[list[str], list[int]]:
    """Merge maximal contiguous axis runs in a transpose permutation.

    Delegates to :func:`coalesce_symbolic_transpose` so all symbolic backends
    share one contiguous-run coalescing implementation.
    """
    return coalesce_symbolic_transpose(out_dims, axes, combine=_dim_product_expr)


def _emit_transpose_body(
    out_dims: typing.Sequence[str],
    axes: typing.Sequence[int],
    diagnostic_node: int | str,
    *,
    value_transform: typing.Callable[[str], str],
) -> list[str]:
    """Emit coalesced tiled + collapsed-axis fallback code for transpose/permute.

    Whenever the innermost output group does not match the innermost source
    group, emits a `#ifdef __CUDA_ARCH__` 16x16 `[16][17]` shared-memory tile
    transpose (100% coalesced reads and writes, zero bank conflicts, exact
    preservation of arbitrary outer batch dimensions and partial edge tiles)
    over the existing 1D `blockDim.x == 256` launch grid.
    """
    group_dims, perm = _collapse_transpose_axes(out_dims, axes)
    group_count = len(perm)
    lines: list[str] = []

    if group_count <= 1:
        # Identity permutation (or 0-D scalar): zero coordinate decoding.
        lines += [
            "  for(std::size_t flat=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;flat<count;flat+=std::size_t(blockDim.x)*gridDim.x){",
            f"    const double value={value_transform('a0[flat]')};",
            f"    out[flat]=generativeqc_tensor::finite(value,error,{diagnostic_node});",
            "  }",
        ]
        return lines

    if perm[-1] != group_count - 1:
        # Uncoalesced innermost source read: emit 16x16 shared-memory tile
        # transpose along (i_last = innermost source group, o_last = innermost
        # output group) for arbitrary rank >= 2.
        o_last = group_count - 1
        src_o = perm[o_last]
        i_last = perm.index(group_count - 1)
        other_groups = [g for g in range(group_count) if g not in (i_last, o_last)]

        g_vars = [f"tg{g}" for g in range(group_count)]
        src_group_vars = [g_vars[perm.index(s)] for s in range(group_count)]
        out_group_vars = list(g_vars)
        m_var = g_vars[i_last]
        n_var = g_vars[o_last]

        src_used_axes = {src_o, *(perm[g] for g in other_groups)}
        out_used_axes = {i_last, *other_groups}
        src_stride_decls, src_strides = _operand_strides(
            src_group_vars, "ts", src_used_axes, indent="    "
        )
        out_stride_decls, out_strides = _operand_strides(
            out_group_vars, "to", out_used_axes, indent="    "
        )

        lines += [
            "#ifdef __CUDA_ARCH__",
            "  if(blockDim.x==256 && count>0){",
            "    __shared__ double tile[16][17];",
            *(
                f"    const std::size_t {g_vars[g]}={group_dims[g]};"
                for g in range(group_count)
            ),
            *src_stride_decls,
            *out_stride_decls,
            "    const std::size_t tx=threadIdx.x&15;",
            "    const std::size_t ty=threadIdx.x>>4;",
            f"    const std::size_t tiles_r=({m_var}-1)/16+1;",
            f"    const std::size_t tiles_c=({n_var}-1)/16+1;",
            "    const std::size_t tiles_rc=tiles_r*tiles_c;",
        ]
        if other_groups:
            other_dims = [g_vars[g] for g in other_groups]
            other_vars = [f"tb{k}" for k in range(len(other_groups))]
            b_hoisted, b_decode = _emit_coord_decode(
                "batch_idx",
                other_dims,
                other_vars,
                range(len(other_groups)),
                indent="      ",
                tag="tb_",
                hoist_indent="    ",
            )
            src_base_expr = _linear_offset_expr(
                [
                    (other_vars[k], src_strides[perm[g]])
                    for k, g in enumerate(other_groups)
                ]
            )
            out_base_expr = _linear_offset_expr(
                [(other_vars[k], out_strides[g]) for k, g in enumerate(other_groups)]
            )
            lines += [
                *b_hoisted,
                f"    const std::size_t total_tiles=({_dim_product_expr(other_dims)})*tiles_rc;",
                "    for(std::size_t t=blockIdx.x;t<total_tiles;t+=gridDim.x){",
                "      std::size_t batch_idx,tr,tc;",
                "      if(total_tiles<=0xffff0000u){",
                "        const unsigned int t32=static_cast<unsigned int>(t);",
                "        const unsigned int trc32=static_cast<unsigned int>(tiles_rc);",
                "        const unsigned int tc32=static_cast<unsigned int>(tiles_c);",
                "        const unsigned int b32=t32/trc32;",
                "        const unsigned int rem32=t32-b32*trc32;",
                "        const unsigned int r32=rem32/tc32;",
                "        batch_idx=b32; tr=r32; tc=rem32-r32*tc32;",
                "      }else{",
                "        batch_idx=t/tiles_rc;",
                "        const std::size_t rem_t=t-batch_idx*tiles_rc;",
                "        tr=rem_t/tiles_c;",
                "        tc=rem_t-tr*tiles_c;",
                "      }",
                *b_decode,
                f"      const std::size_t src_base={src_base_expr};",
                f"      const std::size_t out_base={out_base_expr};",
            ]
            src_base_prefix = "src_base+"
            out_base_prefix = "out_base+"
        else:
            lines += [
                "    for(std::size_t t=blockIdx.x;t<tiles_rc;t+=gridDim.x){",
                "      std::size_t tr,tc;",
                "      if(tiles_rc<=0xffff0000u){",
                "        const unsigned int t32=static_cast<unsigned int>(t);",
                "        const unsigned int tc32=static_cast<unsigned int>(tiles_c);",
                "        const unsigned int r32=t32/tc32;",
                "        tr=r32; tc=t32-r32*tc32;",
                "      }else{",
                "        tr=t/tiles_c;",
                "        tc=t-tr*tiles_c;",
                "      }",
            ]
            src_base_prefix = ""
            out_base_prefix = ""

        src_c_term = (
            "c_in" if src_strides[src_o] == "1" else f"c_in*{src_strides[src_o]}"
        )
        out_r_term = (
            "r_out" if out_strides[i_last] == "1" else f"r_out*{out_strides[i_last]}"
        )
        lines += [
            "      const std::size_t r0=tr<<4;",
            "      const std::size_t c0=tc<<4;",
            "      const std::size_t r_in=r0+tx;",
            "      const std::size_t c_in=c0+ty;",
            f"      if(r_in<{m_var} && c_in<{n_var}){{",
            f"        tile[ty][tx]=a0[{src_base_prefix}{src_c_term}+r_in];",
            "      }",
            "      __syncthreads();",
            "      const std::size_t c_out=c0+tx;",
            "      const std::size_t r_out=r0+ty;",
            f"      if(c_out<{n_var} && r_out<{m_var}){{",
            f"        const double value={value_transform('tile[tx][ty]')};",
            f"        out[{out_base_prefix}{out_r_term}+c_out]=generativeqc_tensor::finite(value,error,{diagnostic_node});",
            "      }",
            "      __syncthreads();",
            "    }",
            "    return;",
            "  }",
            "#endif",
        ]

    # Collapsed-axis 1D path (used on host shims, small blocks, or already
    # coalesced inner-axis permutations).
    g_vars = [f"cg{g}" for g in range(group_count)]
    src_group_vars = [g_vars[perm.index(s)] for s in range(group_count)]
    coord_vars = [f"c{g}" for g in range(group_count)]
    dec_hoisted, dec_lines = _emit_coord_decode(
        "flat",
        g_vars,
        coord_vars,
        range(group_count),
        indent="    ",
        tag="tr_",
    )
    src_stride_decls, src_strides = _operand_strides(
        src_group_vars, "tr_s", range(group_count)
    )
    src_offset = _linear_offset_expr(
        [(coord_vars[g], src_strides[perm[g]]) for g in range(group_count)]
    )
    referenced_text = "\n".join(
        (*dec_hoisted, *src_stride_decls, *dec_lines, src_offset)
    )
    g_decls = [
        f"  const std::size_t {g_vars[g]}={group_dims[g]};"
        for g in range(group_count)
        if re.search(rf"\b{g_vars[g]}\b", referenced_text)
    ]
    lines += [
        *g_decls,
        *dec_hoisted,
        *src_stride_decls,
        "  for(std::size_t flat=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;flat<count;flat+=std::size_t(blockDim.x)*gridDim.x){",
        *dec_lines,
        f"    const double value={value_transform(f'a0[{src_offset}]')};",
        f"    out[flat]=generativeqc_tensor::finite(value,error,{diagnostic_node});",
        "  }",
    ]
    return lines


def _emit_tiled_einsum_fast_path(
    node: typing.Any,
    dims: dict[int, str],
    diagnostic_node: int | str,
) -> list[str]:
    """Emit a bit-exact 16x16 shared-memory tiled CUDA contraction fast path.

    Applies to any binary einsum with nonempty batch-optional `(M, N, K)` label
    groups and unique output labels. Reduction always walks `sorted(k_labels)`
    in exact lexicographic order so FP64/FP32 rounding matches the 1D scalar
    kernel bit-for-bit, with 1 output element per thread (zero wasted FP64 work
    on small/odd extents), 16x global-memory reuse across `[16][17]` tiles, and
    32-bit unsigned tile coordinate decoding when extents fit in 32 bits.
    """
    if len(node.inputs) != 2:
        return []
    g = gemm_contract(node)
    if (
        g is None
        or not g.m_labels
        or not g.n_labels
        or not g.k_labels
        or len(set(g.output_labels)) != len(g.output_labels)
    ):
        return []

    k_order = tuple(sorted(g.k_labels))
    batch_order = g.batch_labels
    out_labels = g.output_labels
    # Align tx (columns) with whichever operand owns the innermost output axis
    # so global stores to `out` are coalesced across warps.
    if out_labels[-1] in g.m_labels:
        row_op, col_op = 1, 0
        row_group, col_group = g.n_labels, g.m_labels
    else:
        row_op, col_op = 0, 1
        row_group, col_group = g.m_labels, g.n_labels

    op_labels = [tuple(lbls) for lbls in node.attrs["labels"]]
    row_labels = op_labels[row_op]
    col_labels = op_labels[col_op]
    row_pos = {lbl: idx for idx, lbl in enumerate(row_labels)}
    col_pos = {lbl: idx for idx, lbl in enumerate(col_labels)}
    out_pos = {lbl: idx for idx, lbl in enumerate(out_labels)}

    # Choose shared-memory load orientations so tx walks the innermost operand
    # axis whenever possible (coalesced NN/NT/TN/TT and swapped tile loads).
    row_trans_load = row_labels[-1] in row_group
    col_trans_load = col_labels[-1] in k_order

    row_spec_dims = [dims[lbl] for lbl in row_labels]
    col_spec_dims = [dims[lbl] for lbl in col_labels]
    out_spec_dims = [dims[lbl] for lbl in out_labels]

    def _needed_axes(
        group_list: typing.Sequence[tuple[int, ...]],
        target_labels: tuple[int, ...],
        pos_map: dict[int, int],
    ) -> set[int]:
        axes: set[int] = set()
        for grp in group_list:
            if not grp:
                continue
            pos = _contiguous_slice_pos(grp, target_labels)
            if pos is not None:
                axes.add(pos + len(grp) - 1)
            else:
                axes.update(pos_map[lbl] for lbl in grp)
        return axes

    row_stride_decls, row_strides = _operand_strides(
        row_spec_dims,
        "tmr",
        _needed_axes((batch_order, row_group, k_order), row_labels, row_pos),
        indent="    ",
    )
    col_stride_decls, col_strides = _operand_strides(
        col_spec_dims,
        "tmc",
        _needed_axes((batch_order, col_group, k_order), col_labels, col_pos),
        indent="    ",
    )
    out_stride_decls, out_strides = _operand_strides(
        out_spec_dims,
        "tmo",
        _needed_axes((batch_order, row_group, col_group), out_labels, out_pos),
        indent="    ",
    )

    def _group_offset_expr(
        grp: tuple[int, ...],
        flat_var: str,
        target_labels: tuple[int, ...],
        pos_map: dict[int, int],
        strides: dict[int, str],
        decoded_vars: dict[int, str],
    ) -> str:
        if not grp:
            return "0"
        pos = _contiguous_slice_pos(grp, target_labels)
        if pos is not None:
            stride = strides[pos + len(grp) - 1]
            return flat_var if stride == "1" else f"{flat_var}*{stride}"
        return _linear_offset_expr(
            [(decoded_vars[lbl], strides[pos_map[lbl]]) for lbl in grp]
        )

    hoisted_dec: list[str] = []

    def _decode_if_needed(
        grp: tuple[int, ...],
        flat_var: str,
        targets: typing.Sequence[tuple[int, ...]],
        tag: str,
        indent: str,
    ) -> tuple[list[str], dict[int, str]]:
        if not grp or all(
            _contiguous_slice_pos(grp, target) is not None for target in targets
        ):
            return [], {}
        var_names = [f"{tag}{lbl}" for lbl in grp]
        h_decls, d_lines = _emit_coord_decode(
            flat_var,
            [dims[lbl] for lbl in grp],
            var_names,
            range(len(grp)),
            indent=indent,
            tag=tag,
            hoist_indent="    ",
        )
        hoisted_dec.extend(h_decls)
        return d_lines, dict(zip(grp, var_names, strict=True))

    batch_dec_lines, batch_vars = _decode_if_needed(
        batch_order, "batch_idx", (row_labels, col_labels, out_labels), "tmb_", "      "
    )
    r_out_targets = (out_labels,) if row_trans_load else (out_labels, row_labels)
    r_out_dec, r_out_vars = _decode_if_needed(
        row_group, "r_out", r_out_targets, "tmro_", "      "
    )
    r_load_dec, r_load_vars = (
        _decode_if_needed(row_group, "r_load", (row_labels,), "tmrl_", "      ")
        if row_trans_load
        else ([], r_out_vars)
    )
    c_out_targets = (out_labels,) if col_trans_load else (out_labels, col_labels)
    c_out_dec, c_out_vars = _decode_if_needed(
        col_group, "c_out", c_out_targets, "tmco_", "      "
    )
    c_load_dec, c_load_vars = (
        _decode_if_needed(col_group, "c_load", (col_labels,), "tmcl_", "      ")
        if col_trans_load
        else ([], c_out_vars)
    )
    kr_dec, kr_vars = _decode_if_needed(
        k_order, "k_r", (row_labels,), "tmkr_", "          "
    )
    kc_dec, kc_vars = _decode_if_needed(
        k_order, "k_c", (col_labels,), "tmkc_", "          "
    )

    m_expr = _dim_product_expr([dims[lbl] for lbl in row_group])
    n_expr = _dim_product_expr([dims[lbl] for lbl in col_group])
    k_expr = _dim_product_expr([dims[lbl] for lbl in k_order])

    lines: list[str] = [
        "#ifdef __CUDA_ARCH__",
        "  if(blockDim.x==256 && count>0){",
        "    __shared__ double tileR[16][17];",
        "    __shared__ double tileC[16][17];",
        f"    const std::size_t m_ext={m_expr};",
        f"    const std::size_t n_ext={n_expr};",
        f"    const std::size_t k_ext={k_expr};",
        *row_stride_decls,
        *col_stride_decls,
        *out_stride_decls,
        *hoisted_dec,
        "    const std::size_t tx=threadIdx.x&15;",
        "    const std::size_t ty=threadIdx.x>>4;",
        "    const std::size_t tiles_r=(m_ext-1)/16+1;",
        "    const std::size_t tiles_c=(n_ext-1)/16+1;",
        "    const std::size_t tiles_rc=tiles_r*tiles_c;",
    ]

    if batch_order:
        b_expr = _dim_product_expr([dims[lbl] for lbl in batch_order])
        lines += [
            f"    const std::size_t total_tiles=({b_expr})*tiles_rc;",
            "    for(std::size_t t=blockIdx.x;t<total_tiles;t+=gridDim.x){",
            "      std::size_t batch_idx,tr,tc;",
            "      if(total_tiles<=0xffff0000u){",
            "        const unsigned int t32=static_cast<unsigned int>(t);",
            "        const unsigned int trc32=static_cast<unsigned int>(tiles_rc);",
            "        const unsigned int tc32=static_cast<unsigned int>(tiles_c);",
            "        const unsigned int b32=t32/trc32;",
            "        const unsigned int rem32=t32-b32*trc32;",
            "        const unsigned int r32=rem32/tc32;",
            "        batch_idx=b32; tr=r32; tc=rem32-r32*tc32;",
            "      }else{",
            "        batch_idx=t/tiles_rc;",
            "        const std::size_t rem_t=t-batch_idx*tiles_rc;",
            "        tr=rem_t/tiles_c;",
            "        tc=rem_t-tr*tiles_c;",
            "      }",
            *batch_dec_lines,
        ]
    else:
        lines += [
            "    for(std::size_t t=blockIdx.x;t<tiles_rc;t+=gridDim.x){",
            "      std::size_t tr,tc;",
            "      if(tiles_rc<=0xffff0000u){",
            "        const unsigned int t32=static_cast<unsigned int>(t);",
            "        const unsigned int tc32=static_cast<unsigned int>(tiles_c);",
            "        const unsigned int r32=t32/tc32;",
            "        tr=r32; tc=t32-r32*tc32;",
            "      }else{",
            "        tr=t/tiles_c;",
            "        tc=t-tr*tiles_c;",
            "      }",
        ]

    lines += [
        "      const std::size_t r0=tr<<4;",
        "      const std::size_t c0=tc<<4;",
        "      const std::size_t r_out=r0+ty;",
        "      const std::size_t c_out=c0+tx;",
        *(["      const std::size_t r_load=r0+tx;"] if row_trans_load else []),
        *(["      const std::size_t c_load=c0+ty;"] if col_trans_load else []),
        *r_out_dec,
        *r_load_dec,
        *c_out_dec,
        *c_load_dec,
    ]

    row_batch_off = _group_offset_expr(
        batch_order, "batch_idx", row_labels, row_pos, row_strides, batch_vars
    )
    col_batch_off = _group_offset_expr(
        batch_order, "batch_idx", col_labels, col_pos, col_strides, batch_vars
    )
    out_batch_off = _group_offset_expr(
        batch_order, "batch_idx", out_labels, out_pos, out_strides, batch_vars
    )
    r_load_var = "r_load" if row_trans_load else "r_out"
    c_load_var = "c_load" if col_trans_load else "c_out"
    row_r_off = _group_offset_expr(
        row_group, r_load_var, row_labels, row_pos, row_strides, r_load_vars
    )
    col_c_off = _group_offset_expr(
        col_group, c_load_var, col_labels, col_pos, col_strides, c_load_vars
    )
    out_r_off = _group_offset_expr(
        row_group, "r_out", out_labels, out_pos, out_strides, r_out_vars
    )
    out_c_off = _group_offset_expr(
        col_group, "c_out", out_labels, out_pos, out_strides, c_out_vars
    )
    kr_off = _group_offset_expr(
        k_order, "k_r", row_labels, row_pos, row_strides, kr_vars
    )
    kc_off = _group_offset_expr(
        k_order, "k_c", col_labels, col_pos, col_strides, kc_vars
    )

    row_base_expr = _linear_offset_expr([(row_batch_off, "1"), (row_r_off, "1")])
    col_base_expr = _linear_offset_expr([(col_batch_off, "1"), (col_c_off, "1")])
    out_idx_expr = _linear_offset_expr(
        [(out_batch_off, "1"), (out_r_off, "1"), (out_c_off, "1")]
    )

    row_load_idx = _linear_offset_expr([(kr_off, "1")], base="row_base")
    col_load_idx = _linear_offset_expr([(kc_off, "1")], base="col_base")
    row_tile_slot = "tileR[tx][ty]" if row_trans_load else "tileR[ty][tx]"
    col_tile_slot = "tileC[tx][ty]" if col_trans_load else "tileC[ty][tx]"
    k_r_expr = "k0+ty" if row_trans_load else "k0+tx"
    k_c_expr = "k0+tx" if col_trans_load else "k0+ty"

    # Preserve exact a0 * a1 multiplication operand order.
    if row_op == 0:
        a_tile_expr, b_tile_expr = "tileR[ty][kt]", "tileC[kt][tx]"
    else:
        a_tile_expr, b_tile_expr = "tileC[kt][tx]", "tileR[ty][kt]"

    coeff_pair = tuple(node.attrs["coefficient"])
    if _is_unit_coeff(coeff_pair):
        value_expr = "sum"
    else:
        value_expr = f"__dmul_rn({fraction_literal(coeff_pair)},sum)"

    lines += [
        f"      const std::size_t row_base={row_base_expr};",
        f"      const std::size_t col_base={col_base_expr};",
        "      double sum=0.0;",
        "      for(std::size_t k0=0;k0<k_ext;k0+=16){",
        "        const std::size_t tile_k=(k_ext-k0<16)?(k_ext-k0):16;",
        f"        const std::size_t k_r={k_r_expr};",
        f"        if({r_load_var}<m_ext && k_r<k_ext){{",
        *kr_dec,
        f"          {row_tile_slot}=a{row_op}[{row_load_idx}];",
        "        }",
        f"        const std::size_t k_c={k_c_expr};",
        f"        if({c_load_var}<n_ext && k_c<k_ext){{",
        *kc_dec,
        f"          {col_tile_slot}=a{col_op}[{col_load_idx}];",
        "        }",
        "        __syncthreads();",
        "        if(r_out<m_ext && c_out<n_ext){",
        "          #pragma unroll",
        "          for(std::size_t kt=0;kt<tile_k;++kt){",
        f"            sum=__dadd_rn(sum,__dmul_rn({a_tile_expr},{b_tile_expr}));",
        "          }",
        "        }",
        "        __syncthreads();",
        "      }",
        "      if(r_out<m_ext && c_out<n_ext){",
        f"        const double value={value_expr};",
        f"        out[{out_idx_expr}]=generativeqc_tensor::finite(value,error,{diagnostic_node});",
        "      }",
        "    }",
        "    return;",
        "  }",
        "#endif",
    ]
    return lines


def _emit_hoisted_einsum_1d(
    node: typing.Any,
    dims: dict[int, str],
    diagnostic_node: int | str,
) -> list[str]:
    """Emit the 1D scalar einsum loop with hoisted strides and multi-level LICM.

    Precomputes operand strides outside the grid-stride loop, decodes output
    coordinates with `(rank - 1)` divisions, hoists outer-loop linear offsets,
    and lifts every loop-invariant operand load to the shallowest reduction
    level where all of its coordinates are defined.
    """
    labels = [tuple(x) for x in node.attrs["labels"]]
    output = tuple(node.attrs["output"])
    all_labels = sorted(dims)
    reduced = [label for label in all_labels if label not in output]
    red_level = {label: lvl for lvl, label in enumerate(reduced)}

    hoisted: list[str] = []
    op_strides: list[dict[int, str]] = []
    for i, (source, source_labels) in enumerate(zip(node.inputs, labels, strict=True)):
        spec_dims = [dim_expr(idx) for idx in source.spec.indices]
        s_decls, s_map = _operand_strides(
            spec_dims, f"es{i}", range(len(source_labels))
        )
        hoisted.extend(s_decls)
        op_strides.append(s_map)

    dec_hoisted, dec_lines = _emit_coord_decode(
        "flat",
        [dims[lbl] for lbl in output],
        [f"l{lbl}" for lbl in output],
        range(len(output)),
        indent="    ",
        tag="eo_",
    )
    hoisted.extend(dec_hoisted)

    # Determine each operand's deepest reduction loop level (-1 if invariant).
    dep_level: list[int] = []
    for source_labels in labels:
        levels = [red_level[lbl] for lbl in source_labels if lbl in red_level]
        dep_level.append(max(levels) if levels else -1)

    lines: list[str] = [
        *hoisted,
        "  for(std::size_t flat=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;flat<count;flat+=std::size_t(blockDim.x)*gridDim.x){",
        *dec_lines,
    ]

    # Precompute each operand's output-only base offset and hoist completely
    # reduction-invariant operand loads outside all reduction loops.
    cur_off: list[str] = []
    loaded_var: dict[int, str] = {}
    for i, source_labels in enumerate(labels):
        out_terms = [
            (f"l{lbl}", op_strides[i][axis])
            for axis, lbl in enumerate(source_labels)
            if lbl not in red_level
        ]
        base_expr = _linear_offset_expr(out_terms)
        if dep_level[i] == -1:
            lines.append(f"    const double f{i}=a{i}[{base_expr}];")
            loaded_var[i] = f"f{i}"
            cur_off.append("0")
        elif base_expr == "0" or len(out_terms) <= 1:
            cur_off.append(base_expr)
        else:
            lines.append(f"    const std::size_t b{i}={base_expr};")
            cur_off.append(f"b{i}")

    lines.append("    double sum=0.0;")
    indent = "    "
    inner_level = len(reduced) - 1
    for lvl, r_lbl in enumerate(reduced):
        lines.append(
            f"{indent}for(std::size_t l{r_lbl}=0;l{r_lbl}<{dims[r_lbl]};++l{r_lbl}){{"
        )
        indent += "  "
        for i, source_labels in enumerate(labels):
            if dep_level[i] < lvl:
                continue
            r_terms = [
                (f"l{r_lbl}", op_strides[i][axis])
                for axis, lbl in enumerate(source_labels)
                if lbl == r_lbl
            ]
            if not r_terms:
                continue
            next_expr = _linear_offset_expr(r_terms, base=cur_off[i])
            if lvl < dep_level[i]:
                off_var = f"o{i}_{lvl}"
                lines.append(f"{indent}const std::size_t {off_var}={next_expr};")
                cur_off[i] = off_var
            elif lvl < inner_level:
                # Operand finishes its reduction dependencies before the
                # innermost loop: load it once here (multi-level LICM).
                lines.append(f"{indent}const double f{i}=a{i}[{next_expr}];")
                loaded_var[i] = f"f{i}"
                cur_off[i] = next_expr
            else:
                cur_off[i] = next_expr

    factors = [
        loaded_var[i] if i in loaded_var else f"a{i}[{cur_off[i]}]"
        for i in range(len(labels))
    ]
    product = factors[0]
    for factor in factors[1:]:
        product = f"__dmul_rn({product},{factor})"
    lines.append(f"{indent}sum=__dadd_rn(sum,{product});")
    for _ in reduced:
        indent = indent[:-2]
        lines.append(f"{indent}}}")

    coeff_pair = tuple(node.attrs["coefficient"])
    if _is_unit_coeff(coeff_pair):
        value_expr = "sum"
    else:
        value_expr = f"__dmul_rn({fraction_literal(coeff_pair)},sum)"
    lines += [
        f"    const double value={value_expr};",
        f"    out[flat]=generativeqc_tensor::finite(value,error,{diagnostic_node});",
        "  }",
    ]
    return lines


def emit_parallel_scalar_reduction_kernel(
    node: typing.Any,
    number: int,
    prefix: str,
    arguments: list[str],
    *,
    batch_dim: bool,
    dynamic_node_number: bool = False,
) -> str | None:
    """Emit a deterministic block-parallel FP64 scalar reduction.

    Flattens the lexicographic reduction domain across one 256-thread block and
    delegates the deterministic block combine to the shared tensor provider.
    Small domains and providers without block reduction keep the historical
    source-major serial order. Callers must opt in explicitly so independent
    physical replay retains its serial acceptance oracle.
    """
    diagnostic_node = "node_number" if dynamic_node_number else number
    if node.spec.indices or node.op not in ("reduce", "einsum"):
        return None

    hoisted: list[str] = []
    decode: list[str] = []
    hoisted32: list[str] = []
    decode32_slots: list[list[str]] = [[] for _ in range(4)]
    terms32: list[str] = []
    decode32_tail: list[str] = []
    term32_tail = ""
    if node.op == "reduce":
        source = node.inputs[0]
        axes = tuple(node.attrs["axes"])
        if axes != tuple(range(len(source.spec.indices))):
            return None
        if (
            any(dim_expr(index) == "q" for index in source.spec.indices)
            and not batch_dim
        ):
            return None
        reduction_count = device_size_expr(source.spec)
        term = "a0[r]"
        terms32 = [
            "a0[r32]",
            "a0[r32+step]",
            "a0[r32+2u*step]",
            "a0[r32+3u*step]",
        ]
        term32_tail = "a0[r32]"
        result = "sum"
    else:
        if tuple(node.attrs["output"]):
            return None
        dims = label_dims(node)
        reduced = sorted(dims)
        if not reduced or ("q" in (dims[label] for label in reduced) and not batch_dim):
            return None
        reduction_count = "*".join(dims[label] for label in reduced)
        dec_hoisted, decode = _emit_coord_decode(
            "r",
            [dims[label] for label in reduced],
            [f"l{label}" for label in reduced],
            range(len(reduced)),
            indent="",
            tag="sr_",
        )
        hoisted.extend(dec_hoisted)
        factors: list[str] = []
        strides64_maps: list[dict[int, str]] = []
        for i, (source, source_labels) in enumerate(
            zip(node.inputs, node.attrs["labels"], strict=True)
        ):
            spec_dims = [dim_expr(idx) for idx in source.spec.indices]
            s_decls, s_map = _operand_strides(
                spec_dims, f"ss{i}", range(len(source_labels))
            )
            hoisted.extend(s_decls)
            strides64_maps.append(s_map)
            offset = _linear_offset_expr(
                [(f"l{lbl}", s_map[axis]) for axis, lbl in enumerate(source_labels)]
            )
            factors.append(f"a{i}[{offset}]")
        term = factors[0]
        for factor in factors[1:]:
            term = f"__dmul_rn({term},{factor})"

        # Build 32-bit unsigned coordinate decode & 4x MLP unrolled parallel
        # path (used whenever reduction_count <= 0xffff0000u). All dims in
        # `reduced` are bounded by `reduction_count`, so 32-bit coordinate
        # decoding is overflow-free. Operands with repeated reduced labels
        # (e.g. trace `ii->` or diagonal `iii->`) can exceed `reduction_count`
        # in total storage extent, so they reuse the hoisted 64-bit `std::size_t`
        # strides from `strides64_maps` to guarantee overflow-free indexing.
        distinct_dims = sorted({dims[label] for label in reduced})
        dim32_map = {d: f"d32_{idx}" for idx, d in enumerate(distinct_dims)}
        red_dims32 = [dim32_map[dims[label]] for label in reduced]
        strides32_maps: list[dict[int, str]] = []
        stride32_decls: list[str] = []
        for i, (source, source_labels) in enumerate(
            zip(node.inputs, node.attrs["labels"], strict=True)
        ):
            if len(set(source_labels)) != len(source_labels):
                strides32_maps.append(strides64_maps[i])
                continue
            spec_dims32 = [dim32_map[dim_expr(idx)] for idx in source.spec.indices]
            s_decls32, s_map32 = _operand_strides(
                spec_dims32,
                f"u{i}",
                range(len(source_labels)),
                indent="    ",
                index_type="unsigned int",
            )
            stride32_decls.extend(s_decls32)
            strides32_maps.append(s_map32)

        slot_exprs = ["r32", "r32+step", "r32+2u*step", "r32+3u*step"]
        for slot in range(4):
            h32, d32 = _emit_coord_decode(
                slot_exprs[slot],
                red_dims32,
                [f"u{slot}_l{label}" for label in reduced],
                range(len(reduced)),
                indent="      ",
                tag=f"u{slot}_",
                hoist_indent="    ",
                index_type="unsigned int",
            )
            hoisted32.extend(h32)
            decode32_slots[slot] = d32
            f32: list[str] = []
            for i, source_labels in enumerate(node.attrs["labels"]):
                off32 = _linear_offset_expr(
                    [
                        (f"u{slot}_l{lbl}", strides32_maps[i][axis])
                        for axis, lbl in enumerate(source_labels)
                    ]
                )
                f32.append(f"a{i}[{off32}]")
            t32 = f32[0]
            for factor in f32[1:]:
                t32 = f"__dmul_rn({t32},{factor})"
            terms32.append(t32)

        ht, decode32_tail = _emit_coord_decode(
            "r32",
            red_dims32,
            [f"ut_l{label}" for label in reduced],
            range(len(reduced)),
            indent="      ",
            tag="ut_",
            hoist_indent="    ",
            index_type="unsigned int",
        )
        hoisted32.extend(ht)
        ft: list[str] = []
        for i, source_labels in enumerate(node.attrs["labels"]):
            offt = _linear_offset_expr(
                [
                    (f"ut_l{lbl}", strides32_maps[i][axis])
                    for axis, lbl in enumerate(source_labels)
                ]
            )
            ft.append(f"a{i}[{offt}]")
        term32_tail = ft[0]
        for factor in ft[1:]:
            term32_tail = f"__dmul_rn({term32_tail},{factor})"

        # Emit only dim32 declarations referenced by the 32-bit path.
        body32_text = "\n".join(
            (
                *hoisted32,
                *stride32_decls,
                *(line for slot in decode32_slots for line in slot),
                *decode32_tail,
                *terms32,
                term32_tail,
            )
        )
        dim32_decls = [
            f"    const unsigned int {dvar}=static_cast<unsigned int>({dname});"
            for dname, dvar in dim32_map.items()
            if re.search(rf"\b{dvar}\b", body32_text)
        ]
        hoisted32 = [*dim32_decls, *hoisted32, *stride32_decls]

        coeff_pair = tuple(node.attrs["coefficient"])
        result = (
            "sum"
            if _is_unit_coeff(coeff_pair)
            else f"__dmul_rn({fraction_literal(coeff_pair)},sum)"
        )

    def contribution(indent: str) -> list[str]:
        return [
            *(f"{indent}{line}" for line in decode),
            f"{indent}sum=__dadd_rn(sum,{term});",
        ]

    serial = "\n".join(contribution("      "))
    parallel = "\n".join(contribution("      "))
    unroll4_lines: list[str] = []
    for slot in range(4):
        unroll4_lines.extend(decode32_slots[slot])
        unroll4_lines.append(f"      const double p{slot}={terms32[slot]};")
    for slot in range(4):
        unroll4_lines.append(f"      sum=__dadd_rn(sum,p{slot});")
    unroll4_body = "\n".join(unroll4_lines)
    tail32_body = "\n".join(
        [*decode32_tail, f"      sum=__dadd_rn(sum,{term32_tail});"]
    )
    hoisted32_block = ("\n".join(hoisted32) + "\n") if hoisted32 else ""
    orbital_declaration = (
        "  const std::size_t n=o+v;\n"
        if any(
            dim_expr(index) == "n"
            for source in node.inputs
            for index in source.spec.indices
        )
        else ""
    )
    hoisted_block = ("\n".join(hoisted) + "\n") if hoisted else ""
    return f"""__global__ void {prefix}_node_{number}({",".join(arguments)}){{
{orbital_declaration}{hoisted_block}#if GENERATIVEQC_TENSOR_HAS_STRICT_FP64_BLOCK_REDUCE
  using BlockReduce = generativeqc::tensor::StrictFp64BlockReduce<256>;
  __shared__ BlockReduce::TempStorage temp_storage;
#endif
  const std::size_t reduction_count={reduction_count};
#if GENERATIVEQC_TENSOR_HAS_STRICT_FP64_BLOCK_REDUCE
  if(reduction_count<32)
#endif
  {{
    if(threadIdx.x==0){{
      double sum=0.0;
      for(std::size_t r=0;r<reduction_count;++r){{
{serial}
      }}
      out[0]=generativeqc_tensor::finite({result},error,{diagnostic_node});
    }}
    return;
  }}
#if GENERATIVEQC_TENSOR_HAS_STRICT_FP64_BLOCK_REDUCE
  double sum=0.0;
  if(reduction_count<=0xffff0000u){{
{hoisted32_block}    const unsigned int rc32=static_cast<unsigned int>(reduction_count);
    const unsigned int step=static_cast<unsigned int>(blockDim.x);
    const unsigned int step4=step*4u;
    const unsigned int limit4=rc32>3u*step?rc32-3u*step:0u;
    unsigned int r32=static_cast<unsigned int>(threadIdx.x);
    for(;r32<limit4;r32+=step4){{
{unroll4_body}
    }}
    for(;r32<rc32;r32+=step){{
{tail32_body}
    }}
  }}else{{
    for(std::size_t r=threadIdx.x;r<reduction_count;r+=blockDim.x){{
{parallel}
    }}
  }}
  sum=BlockReduce::sum(sum,temp_storage);
  if(threadIdx.x==0)
    out[0]=generativeqc_tensor::finite({result},error,{diagnostic_node});
#endif
}}"""


def emit_cuda_kernel(
    node: typing.Any,
    number: int,
    prefix: str,
    names: dict[int, str],
    *,
    batch_dim: bool = False,
    parallel_scalar_reductions: bool = False,
    dimension_names: tuple[str, ...] = ("o", "v"),
    dynamic_node_number: bool = False,
) -> str:
    """Emit node arithmetic, optionally binding its diagnostic ID at launch."""
    del names
    diagnostic_node = "node_number" if dynamic_node_number else number
    diagnostic_error = "node_number+1" if dynamic_node_number else number + 1
    size = device_size_expr(node.spec)
    arguments = [
        f"const {'std::int64_t' if source.spec.dtype == 'int64' else 'double'}* a{i}"
        for i, source in enumerate(node.inputs)
    ]
    arguments += ["double* out", *(f"std::size_t {name}" for name in dimension_names)]
    if canonical_d2_consumer(node):
        arguments += ["const double* canonical_eps", "double canonical_level_shift"]
    if batch_dim:
        arguments.append("std::size_t q")
    arguments.append("int* error")
    if dynamic_node_number:
        arguments.append("int node_number")
    if parallel_scalar_reductions:
        parallel = emit_parallel_scalar_reduction_kernel(
            node,
            number,
            prefix,
            arguments,
            batch_dim=batch_dim,
            dynamic_node_number=dynamic_node_number,
        )
        if parallel is not None:
            return parallel
    uses_complete_orbital = any(
        dim_expr(index) == "n"
        for spec in (node.spec, *(source.spec for source in node.inputs))
        for index in spec.indices
    )
    uses_pairs = any(
        dim_expr(index) == "occupied_pairs"
        for spec in (node.spec, *(source.spec for source in node.inputs))
        for index in spec.indices
    )
    lines = [
        f"__global__ void {prefix}_node_{number}({','.join(arguments)}){{",
        *(
            ["  [[maybe_unused]] const std::size_t n=o+v;"]
            if uses_complete_orbital
            else []
        ),
        *([occupied_pair_declaration(checked=False)] if uses_pairs else []),
        f"  const std::size_t count={size};",
    ]
    grid_loop = "  for(std::size_t flat=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;flat<count;flat+=std::size_t(blockDim.x)*gridDim.x){"

    if node.op == "constant":
        lines += [grid_loop, f"    out[flat]={runtime_constant(node)};", "  }"]
    elif node.op == "reshape":
        lines += [grid_loop, "    out[flat]=a0[flat];", "  }"]
    elif node.op == "add":
        coeffs = [tuple(c) for c in node.attrs["coefficients"]]
        if node.spec.dtype == "float32":
            if len(coeffs) == 1:
                expression = f"__fmul_rn({_float32_native_source(fraction_literal(coeffs[0]))},a0[flat])"
            else:
                if _is_unit_coeff(coeffs[0]):
                    expression = "a0[flat]"
                elif _is_neg_unit_coeff(coeffs[0]):
                    expression = "(-a0[flat])"
                else:
                    expression = f"__fmul_rn({_float32_native_source(fraction_literal(coeffs[0]))},a0[flat])"
                for index, coefficient in enumerate(coeffs[1:], 1):
                    if _is_unit_coeff(coefficient):
                        expression = f"__fadd_rn({expression},a{index}[flat])"
                    elif _is_neg_unit_coeff(coefficient):
                        expression = f"__fsub_rn({expression},a{index}[flat])"
                    else:
                        lit = _float32_native_source(fraction_literal(coefficient))
                        expression = (
                            f"__fadd_rn({expression},__fmul_rn({lit},a{index}[flat]))"
                        )
        elif len(coeffs) == 1:
            expression = f"{fraction_literal(coeffs[0])}*a0[flat]"
        else:
            parts: list[str] = []
            for index, coefficient in enumerate(coeffs):
                if index == 0:
                    if _is_unit_coeff(coefficient):
                        parts.append("a0[flat]")
                    elif _is_neg_unit_coeff(coefficient):
                        parts.append("(-a0[flat])")
                    else:
                        parts.append(f"{fraction_literal(coefficient)}*a0[flat]")
                elif _is_unit_coeff(coefficient):
                    parts.append(f" + a{index}[flat]")
                elif _is_neg_unit_coeff(coefficient):
                    parts.append(f" - a{index}[flat]")
                else:
                    parts.append(f" + {fraction_literal(coefficient)}*a{index}[flat]")
            expression = "".join(parts)
        lines += [
            grid_loop,
            f"    const double value={expression};",
            f"    out[flat]=generativeqc_tensor::finite(value,error,{diagnostic_node});",
            "  }",
        ]
    elif node.op == "divide":
        denominator = "a1[flat]"
        if canonical_d2_consumer(node):
            denominator = (
                "(canonical_eps ? ::generativeqc::cc::generated::canonical_d2_at("
                "flat,o,v,canonical_eps,canonical_level_shift) : a1[flat])"
            )
        lines += [
            grid_loop,
            f"    out[flat]=generativeqc_tensor::quotient(a0[flat],{denominator},error,{diagnostic_node});",
            "  }",
        ]
    elif node.op == "multiply":
        lines += [
            grid_loop,
            f"    out[flat]=generativeqc_tensor::finite(__dmul_rn(a0[flat],a1[flat]),error,{diagnostic_node});",
            "  }",
        ]
    elif node.op == "scaled_bilinear":
        args = ",".join(f"a{i}[flat]" for i in range(6))
        lines += [
            grid_loop,
            f"    out[flat]=triples_scaled_bilinear({args},error,{diagnostic_node});",
            "  }",
        ]
    elif node.op == "broadcast":
        source = node.inputs[0]
        axes = tuple(node.attrs["axes"])
        out_dims = [dim_expr(index) for index in node.spec.indices]
        src_dims = [dim_expr(index) for index in source.spec.indices]
        rank = len(out_dims)
        if not axes:
            # Scalar broadcast: hoist the single load + finiteness audit outside
            # the grid-stride loop (zero integer divisions).
            lines += [
                f"  if(count){{const double bcast_v=generativeqc_tensor::finite(a0[0],error,{diagnostic_node});",
                f"  {grid_loop}",
                "    out[flat]=bcast_v;",
                "  }}",
            ]
        elif axes == tuple(range(len(axes))) and len(axes) < rank:
            inner_expr = _dim_product_expr(out_dims[len(axes) :])
            lines += [
                "  if(count){",
                f"    const std::size_t bcast_inner={inner_expr};",
                "    if(count<=0xffff0000U){",
                "      const unsigned int inner32=static_cast<unsigned int>(bcast_inner);",
                f"      {grid_loop}",
                f"        out[flat]=generativeqc_tensor::finite(a0[static_cast<unsigned int>(flat)/inner32],error,{diagnostic_node});",
                "      }",
                "    }else{",
                f"      {grid_loop}",
                f"        out[flat]=generativeqc_tensor::finite(a0[flat/bcast_inner],error,{diagnostic_node});",
                "      }",
                "    }",
                "  }",
            ]
        elif axes == tuple(range(rank - len(axes), rank)) and len(axes) < rank:
            inner_expr = _dim_product_expr(out_dims[rank - len(axes) :])
            lines += [
                "  if(count){",
                f"    const std::size_t bcast_inner={inner_expr};",
                "    if(count<=0xffff0000U){",
                "      const unsigned int inner32=static_cast<unsigned int>(bcast_inner);",
                f"      {grid_loop}",
                f"        out[flat]=generativeqc_tensor::finite(a0[static_cast<unsigned int>(flat)%inner32],error,{diagnostic_node});",
                "      }",
                "    }else{",
                f"      {grid_loop}",
                f"        out[flat]=generativeqc_tensor::finite(a0[flat%bcast_inner],error,{diagnostic_node});",
                "      }",
                "    }",
                "  }",
            ]
        else:
            coords = [f"c{axis}" for axis in range(rank)]
            dec_hoisted, dec_lines = _emit_coord_decode(
                "flat", out_dims, coords, set(axes), indent="    ", tag="op_"
            )
            src_stride_decls, src_strides = _operand_strides(
                src_dims, "op_s", range(len(src_dims))
            )
            lines += [*dec_hoisted, *src_stride_decls, grid_loop, *dec_lines]
            index = _linear_offset_expr(
                [(coords[axis], src_strides[j]) for j, axis in enumerate(axes)]
            )
            lines.append(
                f"    out[flat]=generativeqc_tensor::finite(a0[{index}],error,{diagnostic_node});"
            )
            lines.append("  }")
    elif node.op in (
        "reduce",
        "runtime_indexed_select",
        "runtime_indexed_scatter_add",
    ):
        source = node.inputs[0]
        axes = tuple(node.attrs["axes"])
        out_dims = [dim_expr(index) for index in node.spec.indices]
        src_dims = [dim_expr(index) for index in source.spec.indices]
        coords = [f"c{axis}" for axis in range(len(out_dims))]
        used_coords = set(range(len(coords)))
        dec_hoisted, dec_lines = _emit_coord_decode(
            "flat", out_dims, coords, used_coords, indent="    ", tag="op_"
        )
        src_stride_decls, src_strides = _operand_strides(
            src_dims, "op_s", range(len(src_dims))
        )
        lines += [*dec_hoisted, *src_stride_decls, grid_loop, *dec_lines]
        if node.op == "reduce":
            remaining = iter(coords)
            out_terms: list[tuple[str, str]] = []
            red_axes = sorted(axes)
            for src_axis in range(len(src_dims)):
                if src_axis not in axes:
                    out_terms.append((next(remaining), src_strides[src_axis]))
            base_expr = _linear_offset_expr(out_terms)
            if base_expr == "0" or len(out_terms) <= 1:
                cur_off = base_expr
            else:
                lines.append(f"    const std::size_t r_base={base_expr};")
                cur_off = "r_base"
            lines.append("    double sum=0.0;")
            # Match the source-major CPU accumulation order for each output.
            indent = "    "
            for lvl, axis in enumerate(red_axes):
                lines.append(
                    f"{indent}for(std::size_t r{axis}=0;r{axis}<{src_dims[axis]};++r{axis}){{"
                )
                indent += "  "
                next_off = _linear_offset_expr(
                    [(f"r{axis}", src_strides[axis])], base=cur_off
                )
                if lvl < len(red_axes) - 1:
                    lines.append(f"{indent}const std::size_t ro{lvl}={next_off};")
                    cur_off = f"ro{lvl}"
                else:
                    cur_off = next_off
            lines.append(f"{indent}sum=__dadd_rn(sum,a0[{cur_off}]);")
            for _ in red_axes:
                indent = indent[:-2]
                lines.append(f"{indent}}}")
            lines.append(
                f"    out[flat]=generativeqc_tensor::finite(sum,error,{diagnostic_node});"
            )
        elif node.op == "runtime_indexed_select":
            remaining = iter(coords[1:])
            source_terms: list[tuple[str, str]] = []
            lines.append("    bool valid=true;")
            for axis, index in enumerate(source.spec.indices):
                if axis in axes:
                    map_index = axes.index(axis) + 1
                    lines += [
                        f"    const auto m{axis}=a{map_index}[c0];",
                        f"    valid=valid && m{axis}>=0 && static_cast<std::size_t>(m{axis})<{dim_expr(index)};",
                    ]
                    source_terms.append(
                        (f"static_cast<std::size_t>(m{axis})", src_strides[axis])
                    )
                else:
                    source_terms.append((next(remaining), src_strides[axis]))
            index = _linear_offset_expr(source_terms)
            lines += [
                f"    if(!valid){{atomicCAS(error,0,{diagnostic_error});out[flat]=0.0;continue;}}",
                f"    out[flat]=generativeqc_tensor::finite(a0[{index}],error,{diagnostic_node});",
            ]
        else:
            # One writer per destination, reducing matching lanes in source order.
            # This deliberately avoids atomic FP adds and their nondeterminism.
            tail_coords = [
                coord for axis, coord in enumerate(coords) if axis not in axes
            ]
            tail_expr = _linear_offset_expr(
                [
                    (coord, src_strides[src_axis])
                    for src_axis, coord in enumerate(tail_coords, 1)
                ]
            )
            if tail_expr == "0" or len(tail_coords) <= 1:
                base_str = tail_expr
            else:
                lines.append(f"    const std::size_t sc_base={tail_expr};")
                base_str = "sc_base"
            lane_index = _linear_offset_expr([("lane", src_strides[0])], base=base_str)
            lines += [
                "    double sum=0.0;",
                "    for(std::size_t lane=0;lane<q;++lane){",
                "      bool valid=true,match=true;",
            ]
            for map_index, axis in enumerate(axes, 1):
                dim = out_dims[axis]
                lines += [
                    f"      const auto m{axis}=a{map_index}[lane];",
                    f"      valid=valid && m{axis}>=0 && static_cast<std::size_t>(m{axis})<{dim};",
                    f"      match=match && static_cast<std::size_t>(m{axis})==c{axis};",
                ]
            lines += [
                f"      if(!valid){{atomicCAS(error,0,{diagnostic_error});continue;}}",
                f"      if(match) sum=__dadd_rn(sum,a0[{lane_index}]);",
                "    }",
                f"    out[flat]=generativeqc_tensor::finite(sum,error,{diagnostic_node});",
            ]
        lines.append("  }")
    elif node.op == "einsum":
        labels = [tuple(x) for x in node.attrs["labels"]]
        output = tuple(node.attrs["output"])
        dims = label_dims(node)
        reduced = [label for label in sorted(dims) if label not in output]
        if (
            len(node.inputs) == 1
            and not reduced
            and len(labels[0]) == len(output)
            and len(set(labels[0])) == len(output)
            and set(labels[0]) == set(output)
        ):
            # Unary non-reducing permutation: share the coalesced tiled
            # transpose path while keeping exact `0.0 + x` / coefficient bits.
            perm_axes = tuple(labels[0].index(lbl) for lbl in output)
            coeff_pair = tuple(node.attrs["coefficient"])
            if _is_unit_coeff(coeff_pair):
                transform: typing.Callable[[str], str] = lambda x: f"__dadd_rn(0.0,{x})"
            else:
                coeff_lit = fraction_literal(coeff_pair)
                transform = lambda x, lit=coeff_lit: (
                    f"__dmul_rn({lit},__dadd_rn(0.0,{x}))"
                )
            lines += _emit_transpose_body(
                [dims[lbl] for lbl in output],
                perm_axes,
                diagnostic_node,
                value_transform=transform,
            )
        else:
            lines += _emit_tiled_einsum_fast_path(node, dims, diagnostic_node)
            lines += _emit_hoisted_einsum_1d(node, dims, diagnostic_node)
    elif node.op == "slice":
        source = node.inputs[0]
        ranges = tuple(node.attrs["ranges"])
        rank = len(node.spec.indices)
        if len(ranges) != rank:
            raise ValueError("runtime RCCSD CUDA slice rank mismatch")
        out_dims = [dim_expr(index) for index in node.spec.indices]
        src_dims = [dim_expr(index) for index in source.spec.indices]
        coords = [f"c{axis}" for axis in range(rank)]
        dec_hoisted, dec_lines = _emit_coord_decode(
            "flat", out_dims, coords, range(rank), indent="    ", tag="sl_"
        )
        src_stride_decls, src_strides = _operand_strides(src_dims, "sl_s", range(rank))
        source_terms = []
        for axis in range(rank):
            bound = runtime_bound(ranges[axis][0], source.spec.indices[axis])
            coord = coords[axis] if bound == "0" else f"({coords[axis]}+{bound})"
            source_terms.append((coord, src_strides[axis]))
        source_index = _linear_offset_expr(source_terms)
        lines += [
            *dec_hoisted,
            *src_stride_decls,
            grid_loop,
            *dec_lines,
            f"    const double value=a0[{source_index}];",
            f"    out[flat]=generativeqc_tensor::finite(value,error,{diagnostic_node});",
            "  }",
        ]
    elif node.op == "scatter_add":
        source = node.inputs[0]
        axis = node.attrs["axis"]
        positions = tuple(node.attrs["positions"])
        if not positions or positions != tuple(range(positions[0], positions[-1] + 1)):
            raise ValueError("runtime RCCSD CUDA scatter requires contiguous positions")
        offset = runtime_bound(positions[0], node.spec.indices[axis])
        source_dim = dim_expr(source.spec.indices[axis])
        rank = len(node.spec.indices)
        out_dims = [dim_expr(index) for index in node.spec.indices]
        src_dims = [dim_expr(index) for index in source.spec.indices]
        coords = [f"c{target_axis}" for target_axis in range(rank)]
        dec_hoisted, dec_lines = _emit_coord_decode(
            "flat", out_dims, coords, range(rank), indent="    ", tag="sc_"
        )
        src_stride_decls, src_strides = _operand_strides(src_dims, "sc_s", range(rank))
        source_terms = [
            (
                (f"({coords[a]}-{offset})" if offset != "0" else coords[a])
                if a == axis
                else coords[a],
                src_strides[a],
            )
            for a in range(rank)
        ]
        source_index = _linear_offset_expr(source_terms)
        out_of_range = (
            f"c{axis}>={source_dim}"
            if offset == "0"
            else f"c{axis}<{offset} || c{axis}>={offset}+{source_dim}"
        )
        lines += [
            *dec_hoisted,
            *src_stride_decls,
            grid_loop,
            *dec_lines,
            f"    if({out_of_range}){{",
            "      out[flat]=0.0;",
            "    }else{",
            f"      const double value=a0[{source_index}];",
            f"      out[flat]=generativeqc_tensor::finite(value,error,{diagnostic_node});",
            "    }",
            "  }",
        ]
    elif node.op == "transpose":
        rank = len(node.spec.indices)
        axes = tuple(node.attrs["axes"])
        if len(axes) != rank or sorted(axes) != list(range(rank)):
            raise ValueError("invalid native RCCSD CUDA transpose permutation")
        lines += _emit_transpose_body(
            [dim_expr(index) for index in node.spec.indices],
            axes,
            diagnostic_node,
            value_transform=lambda x: x,
        )
    else:
        raise ValueError(f"unsupported native RCCSD CUDA op {node.op}")
    lines.append("}")
    source = "\n".join(lines)
    if node.spec.dtype == "float32":
        source = _float32_native_source(source)
    return source


class CudaKernelPool:
    """Intern exact emitted kernels within one CUDA translation unit/namespace.

    Only the entry symbol and diagnostic node number are abstracted. The full
    emitted signature/body still authenticates dimensions, dtype, indexing,
    coefficients, reduction order and error checks. Runners retain every launch
    and pass their original node number, so sharing changes compilation work,
    not graph work, arena lifetimes or failure attribution.
    Distinct translation units in the same C++ namespace must use distinct
    owner identifiers so equivalent kernels cannot introduce duplicate symbols.
    """

    def __init__(self, owner: str) -> None:
        if not isinstance(owner, str) or not re.fullmatch(
            r"[A-Za-z_][A-Za-z0-9_]*", owner
        ):
            raise ValueError("CUDA kernel pool owner must be a C++ identifier")
        self._owner = owner
        self._symbols: dict[str, str] = {}

    def emit(
        self,
        node: typing.Any,
        *,
        batch_dim: bool = False,
        parallel_scalar_reductions: bool = False,
        dimension_names: tuple[str, ...] = ("o", "v"),
    ) -> tuple[str, str]:
        """Return a launch symbol and its definition only on first use."""
        source = emit_cuda_kernel(
            node,
            0,
            "shared",
            {},
            batch_dim=batch_dim,
            parallel_scalar_reductions=parallel_scalar_reductions,
            dimension_names=dimension_names,
            dynamic_node_number=True,
        )
        if source in self._symbols:
            return self._symbols[source], ""
        symbol = self._owner + "_node_" + sha256(source.encode("utf-8")).hexdigest()
        self._symbols[source] = symbol
        return symbol, source.replace("shared_node_0(", f"{symbol}(", 1)


def emit_cuda_program(
    program: Program,
    prefix: str,
    output_type: str,
    *,
    input_overrides: dict[str, str] | None = None,
    arena_field: str | None = None,
    state_type: str = "CudaState",
    batch_dim: bool = False,
    output_fields: tuple[str, ...] | None = None,
    reset_error: bool = True,
    prepared_contractions: str | None = None,
    kernel_prefix: str | None = None,
    emit_kernels: bool = True,
    elide_native_copy_roundtrips: bool = False,
    parallel_scalar_reductions: bool = False,
    reuse_plan: IterationReusePlan | None = None,
    reuse_phase: typing.Literal["prepare", "dynamic"] | None = None,
    reuse_storage_nodes: tuple[typing.Any, ...] | None = None,
    retained_arena_field: str | None = None,
    dimension_names: tuple[str, ...] = ("o", "v"),
    kernel_pool: CudaKernelPool | None = None,
) -> str:
    """Emit every scheduled CUDA launch, optionally reusing locally owned kernels."""
    if kernel_pool is not None and (not emit_kernels or kernel_prefix is not None):
        raise ValueError("shared kernels require locally emitted kernel ownership")
    # Enforce compiler-owned PrecisionSchedule admission before emitting any
    # CUDA kernel or cuBLAS GEMM dispatch (especially FP32 warmup schedules).
    schedule = validate_dynamic_precision_schedule(program)
    scalar_type = (
        "float"
        if any(value.storage_dtype == "float32" for value in schedule.values)
        else "double"
    )
    names = prepare_program_indices(program)
    if (reuse_plan is None) != (reuse_phase is None):
        raise ValueError("reuse emission requires both a plan and phase")
    # Preparation still executes every proved invariant operation. The storage
    # cut may retain only their boundary values, never redefine either phase.
    invariant = () if reuse_plan is None else reuse_plan.invariant_nodes
    invariant_ids = {id(node) for node in invariant}
    retained = invariant if reuse_storage_nodes is None else reuse_storage_nodes
    if (
        reuse_storage_nodes is not None or retained_arena_field is not None
    ) and reuse_plan is None:
        raise ValueError("split retention storage requires a proven reuse plan")
    if len(set(retained)) != len(retained) or not set(retained) <= set(invariant):
        raise ValueError(
            "retention storage must contain unique proven invariant values"
        )
    if (
        reuse_storage_nodes is not None
        and reuse_plan is not None
        and not set(invariant_frontier(program, reuse_plan)) <= set(retained)
    ):
        raise ValueError("retention storage must preserve the invariant frontier")
    plan = arena_plan(program, retained_nodes=retained)
    if elide_native_copy_roundtrips and (
        reuse_plan is not None or not emit_kernels or kernel_prefix is not None
    ):
        raise ValueError(
            "native copy roundtrips require the complete original kernel schedule"
        )
    elided_nodes = (
        frozenset(
            analyze_native_copy_roundtrips(
                program,
                dimension_symbol=dim_expr,
                execution_nodes=execution_nodes(program),
            ).elided_nodes
        )
        if elide_native_copy_roundtrips
        else frozenset()
    )
    input_overrides = {} if input_overrides is None else dict(input_overrides)
    kernels = []
    kernel_symbols = {}
    kernel_name = prefix if kernel_prefix is None else kernel_prefix
    for number, node in enumerate(execution_nodes(program)):
        if (
            emit_kernels
            and node.op != "input"
            and not (prepared_contractions and packed_direct_gemm(node) is not None)
        ):
            if kernel_pool is not None:
                symbol, definition = kernel_pool.emit(
                    node,
                    batch_dim=batch_dim,
                    parallel_scalar_reductions=parallel_scalar_reductions,
                    dimension_names=dimension_names,
                )
                kernel_symbols[number] = symbol
                if definition:
                    kernels.append(definition)
            else:
                kernels.append(
                    emit_cuda_kernel(
                        node,
                        number,
                        kernel_name,
                        names,
                        batch_dim=batch_dim,
                        parallel_scalar_reductions=parallel_scalar_reductions,
                        dimension_names=dimension_names,
                    )
                )
    uses_complete_orbital = any(
        dim_expr(index) == "n"
        for node in execution_nodes(program)
        if node.op != "input"
        for index in node.spec.indices
    )
    uses_pairs = uses_occupied_pairs(program)
    lines = kernels + [
        f"static {output_type} run_{prefix}({state_type}& s){{",
        "  auto* arena=s."
        + (
            arena_field
            or (
                "iteration_arena"
                if prefix == "iteration"
                else "replay_arena"
                if prefix == "replay"
                else "response_arena"
            )
        )
        + ";",
        *(f"  const auto {name}=s.{name};" for name in dimension_names),
        *([occupied_pair_declaration(checked=True)] if uses_pairs else []),
        *(["  const auto q=s.q;"] if batch_dim else []),
        *(["  const std::size_t n=checked_add(o,v);"] if uses_complete_orbital else []),
        "  std::size_t cursor=0;",
        f"  auto allocate=[&](std::size_t count)->{scalar_type}*{{{scalar_type}* p=arena+cursor;cursor=checked_add(cursor,count);return p;}};",
        *(
            [
                f"  auto* retained_arena=s.{retained_arena_field};",
                "  std::size_t retained_cursor=0;",
                "  auto retain=[&](std::size_t count)->double*{double* pointer=retained_arena+retained_cursor;retained_cursor=checked_add(retained_cursor,count);return pointer;};",
            ]
            if retained_arena_field is not None
            else []
        ),
        *[
            f"  {scalar_type}* slot{slot}="
            + (
                "retain"
                if retained_arena_field is not None and slot < len(retained)
                else "allocate"
            )
            + f"({size});"
            for slot, size in enumerate(plan.sizes)
        ],
        *(
            [
                "  generativeqc_tensor::cuda_check(cudaMemsetAsync(s.error,0,sizeof(int),s.stream));"
            ]
            if reset_error
            else []
        ),
    ]
    bindings = []
    adapter = TensorLoweringAdapter(program) if prepared_contractions else None
    for number, node in enumerate(execution_nodes(program)):
        if node.op == "input":
            input_name = node.attrs["name"]
            access = (
                input_overrides[input_name]
                if input_name in input_overrides
                else default_input_access(input_name, cuda=True)
            )
            ctype = "std::int64_t" if node.spec.dtype == "int64" else scalar_type
            lines.append(f"  const {ctype}* {names[number]}={access};")
            continue
        lines.append(f"  {scalar_type}* {names[number]}=slot{plan.node_slots[number]};")
        if reuse_phase is not None and (
            (id(node) in invariant_ids) != (reuse_phase == "prepare")
        ):
            continue
        if number in elided_nodes:
            continue
        sources = [names[x._emit_index] for x in node.inputs]
        direct = packed_direct_gemm(node) if prepared_contractions else None
        if direct is not None:
            assert adapter is not None
            slot = len(bindings)
            left_src, right_src = (
                (sources[1], sources[0]) if direct.swapped else (sources[0], sources[1])
            )
            bindings.append(
                contraction_initializer(
                    adapter,
                    node,
                    dim_expr,
                    transpose=(direct.ta, direct.tb),
                    extents=(direct.batch, direct.m, direct.n, direct.k),
                    coefficient=fraction_literal(node.attrs["coefficient"]),
                    operand_order=(1, 0) if direct.swapped else (0, 1),
                )
            )
            shape_q = "q" if batch_dim else "1"
            lines.append(
                f"  {prepared_contractions}.execute({slot},o,v,{shape_q},s.stream,"
                f"{left_src},{right_src},{names[number]},s.error);"
            )
            continue
        count = size_expr(node.spec)
        launch_args = ",".join(
            [
                *sources,
                names[number],
                *(f"s.{name}" for name in dimension_names),
                *(
                    ["s.canonical_eps", "s.canonical_level_shift"]
                    if canonical_d2_consumer(node)
                    else []
                ),
                *(["s.q"] if batch_dim else []),
                "s.error",
                *([str(number)] if kernel_pool is not None else []),
            ]
        )
        launch_symbol = kernel_symbols.get(number, f"{kernel_name}_node_{number}")
        lines += [
            f"  if({count}) {launch_symbol}<<<generativeqc_tensor::blocks(static_cast<generativeqc_tensor::I>({count}),256),256,0,s.stream>>>({launch_args});",
        ]
    if prepared_contractions:
        # Build descriptors once per owner and batch/tail shape, never in run().
        declarations = [
            f"static void bind_{prefix}({state_type}& s,generativeqc::tensor::CudaContractionContext& context,",
            "    std::size_t q,std::size_t& calls,std::size_t& summands){",
            "  const auto o=s.o,v=s.v;",
            *([occupied_pair_declaration(checked=True)] if uses_pairs else []),
            *(["  const auto n=checked_add(o,v);"] if uses_complete_orbital else []),
            f"  {prepared_contractions}.add(o,v,q,{{",
            ",\n".join(bindings),
            "  },context,calls,summands);",
            "}",
        ]
        lines = declarations + lines
    lines.append("  generativeqc_tensor::cuda_check(cudaGetLastError());")
    if output_type == "void":
        lines.append("}")
        return "\n".join(lines)
    outputs = {
        key: names[typing.cast("typing.Any", value)._emit_index]
        for key, value in program.outputs.items()
    }
    returned = resolve_output_fields(
        output_type, outputs, output_fields=output_fields, cuda=True
    )
    lines.append("  return {" + ",".join(returned) + "};")
    lines.append("}")
    return "\n".join(lines)


def emit_independent_cuda(
    strict: Program,
    fast: Program,
    name: str,
    output_type: str,
    *,
    input_overrides: dict[str, str] | None = None,
    kernel_pool: CudaKernelPool | None = None,
) -> str:
    """Dispatch with the same shape/capacity decision used by host admission."""
    arena_field = "replay_arena" if name == "replay" else "response_arena"
    return "\n".join(
        [
            *[
                emit_cuda_program(
                    program,
                    f"{name}_{variant}",
                    output_type,
                    input_overrides=input_overrides,
                    arena_field=arena_field,
                    kernel_pool=kernel_pool,
                )
                for variant, program in (("strict", strict), ("reassociated", fast))
            ],
            (
                f"static {output_type} run_{name}(CudaState& s){{"
                f"return {name}_uses_reassociation(s.o,s.v)?run_{name}_reassociated(s):"
                f"run_{name}_strict(s);}}"
            ),
        ]
    )
