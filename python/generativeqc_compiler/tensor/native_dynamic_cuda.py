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
    flat_coords,
    flat_index,
    fraction_literal,
    label_dims,
    occupied_pair_declaration,
    packed_batched_matrix_gemm,
    packed_matrix_gemm,
    prepare_program_indices,
    resolve_output_fields,
    runtime_bound,
    runtime_constant,
    size_expr,
    uses_occupied_pairs,
    validate_dynamic_precision_schedule,
)
from .native_lowering import contraction_initializer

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

    decode: list[str] = []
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
        result = "sum"
    else:
        if tuple(node.attrs["output"]):
            return None
        dims = label_dims(node)
        reduced = sorted(dims)
        if not reduced or ("q" in (dims[label] for label in reduced) and not batch_dim):
            return None
        reduction_count = "*".join(dims[label] for label in reduced)
        decode.append("std::size_t rem=r;")
        for label in reversed(reduced):
            dim = dims[label]
            decode += [f"const std::size_t l{label}=rem%{dim};", f"rem/={dim};"]
        factors = [
            f"a{i}[{flat_index(tuple(labels), source.spec)}]"
            for i, (source, labels) in enumerate(
                zip(node.inputs, node.attrs["labels"], strict=True)
            )
        ]
        term = factors[0]
        for factor in factors[1:]:
            term = f"__dmul_rn({term},{factor})"
        result = f"__dmul_rn({fraction_literal(node.attrs['coefficient'])},sum)"

    def contribution(indent: str) -> list[str]:
        return [
            *(f"{indent}{line}" for line in decode),
            f"{indent}sum=__dadd_rn(sum,{term});",
        ]

    serial = "\n".join(contribution("      "))
    parallel = "\n".join(contribution("    "))
    orbital_declaration = (
        "  const std::size_t n=o+v;\n"
        if any(
            dim_expr(index) == "n"
            for source in node.inputs
            for index in source.spec.indices
        )
        else ""
    )
    return f"""__global__ void {prefix}_node_{number}({",".join(arguments)}){{
{orbital_declaration}#if GENERATIVEQC_TENSOR_HAS_STRICT_FP64_BLOCK_REDUCE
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
  for(std::size_t r=threadIdx.x;r<reduction_count;r+=blockDim.x){{
{parallel}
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
        *(["  const std::size_t n=o+v;"] if uses_complete_orbital else []),
        *([occupied_pair_declaration(checked=False)] if uses_pairs else []),
        f"  const std::size_t count={size};",
        "  for(std::size_t flat=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;flat<count;flat+=std::size_t(blockDim.x)*gridDim.x){",
    ]
    if node.op == "constant":
        lines.append(f"out[flat]={runtime_constant(node)};")
    elif node.op == "reshape":
        lines.append("out[flat]=a0[flat];")
    elif node.op == "add":
        terms = [
            f"{fraction_literal(c)}*a{i}[flat]"
            for i, c in enumerate(node.attrs["coefficients"])
        ]
        expression = " + ".join(terms)
        if node.spec.dtype == "float32":
            terms = [
                f"__fmul_rn({_float32_native_source(fraction_literal(coefficient))},a{index}[flat])"
                for index, coefficient in enumerate(node.attrs["coefficients"])
            ]
            expression = terms[0]
            for term in terms[1:]:
                expression = f"__fadd_rn({expression},{term})"
        lines += [
            f"    const double value={expression};",
            f"    out[flat]=generativeqc_tensor::finite(value,error,{diagnostic_node});",
        ]
    elif node.op == "divide":
        denominator = "a1[flat]"
        if canonical_d2_consumer(node):
            denominator = (
                "(canonical_eps ? ::generativeqc::cc::generated::canonical_d2_at("
                "flat,o,v,canonical_eps,canonical_level_shift) : a1[flat])"
            )
        lines += [
            f"    out[flat]=generativeqc_tensor::quotient(a0[flat],{denominator},error,{diagnostic_node});"
        ]
    elif node.op == "multiply":
        lines.append(
            f"    out[flat]=generativeqc_tensor::finite(__dmul_rn(a0[flat],a1[flat]),error,{diagnostic_node});"
        )
    elif node.op == "scaled_bilinear":
        args = ",".join(f"a{i}[flat]" for i in range(6))
        lines.append(
            f"    out[flat]=triples_scaled_bilinear({args},error,{diagnostic_node});"
        )
    elif node.op in (
        "broadcast",
        "reduce",
        "runtime_indexed_select",
        "runtime_indexed_scatter_add",
    ):
        source = node.inputs[0]
        axes = tuple(node.attrs["axes"])
        coords = [f"c{axis}" for axis in range(len(node.spec.indices))]
        used_coords = set(axes) if node.op == "broadcast" else set(range(len(coords)))
        if coords:
            lines.append("    std::size_t rem=flat;")
        for axis in reversed(range(len(coords))):
            dim = dim_expr(node.spec.indices[axis])
            if axis in used_coords:
                lines.append(f"    const std::size_t c{axis}=rem%{dim};")
            lines.append(f"    rem/={dim};")
        if node.op == "broadcast":
            index = flat_coords([coords[axis] for axis in axes], source.spec)
            lines.append(
                f"    out[flat]=generativeqc_tensor::finite(a0[{index}],error,{diagnostic_node});"
            )
        elif node.op == "reduce":
            remaining = iter(coords)
            source_coords = [
                f"r{axis}" if axis in axes else next(remaining)
                for axis in range(len(source.spec.indices))
            ]
            lines.append("    double sum=0.0;")
            # Match the source-major CPU accumulation order for each output.
            for axis in sorted(axes):
                lines.append(
                    f"    for(std::size_t r{axis}=0;r{axis}<{dim_expr(source.spec.indices[axis])};++r{axis}){{"
                )
            index = flat_coords(source_coords, source.spec)
            lines.append(f"    sum=__dadd_rn(sum,a0[{index}]);")
            lines += ["    }"] * len(axes)
            lines.append(
                f"    out[flat]=generativeqc_tensor::finite(sum,error,{diagnostic_node});"
            )
        elif node.op == "runtime_indexed_select":
            remaining = iter(coords[1:])
            source_coords = []
            lines.append("    bool valid=true;")
            for axis, index in enumerate(source.spec.indices):
                if axis in axes:
                    map_index = axes.index(axis) + 1
                    lines += [
                        f"    const auto m{axis}=a{map_index}[c0];",
                        f"    valid=valid && m{axis}>=0 && static_cast<std::size_t>(m{axis})<{dim_expr(index)};",
                    ]
                    source_coords.append(f"static_cast<std::size_t>(m{axis})")
                else:
                    source_coords.append(next(remaining))
            index = flat_coords(source_coords, source.spec)
            lines += [
                f"    if(!valid){{atomicCAS(error,0,{diagnostic_error});out[flat]=0.0;continue;}}",
                f"    out[flat]=generativeqc_tensor::finite(a0[{index}],error,{diagnostic_node});",
            ]
        else:
            # One writer per destination, reducing matching lanes in source order.
            # This deliberately avoids atomic FP adds and their nondeterminism.
            source_coords = [
                "lane",
                *[coord for axis, coord in enumerate(coords) if axis not in axes],
            ]
            index = flat_coords(source_coords, source.spec)
            lines += [
                "    double sum=0.0;",
                "    for(std::size_t lane=0;lane<q;++lane){",
                "      bool valid=true,match=true;",
            ]
            for map_index, axis in enumerate(axes, 1):
                dim = dim_expr(node.spec.indices[axis])
                lines += [
                    f"      const auto m{axis}=a{map_index}[lane];",
                    f"      valid=valid && m{axis}>=0 && static_cast<std::size_t>(m{axis})<{dim};",
                    f"      match=match && static_cast<std::size_t>(m{axis})==c{axis};",
                ]
            lines += [
                f"      if(!valid){{atomicCAS(error,0,{diagnostic_error});continue;}}",
                f"      if(match) sum=__dadd_rn(sum,a0[{index}]);",
                "    }",
                f"    out[flat]=generativeqc_tensor::finite(sum,error,{diagnostic_node});",
            ]
    elif node.op == "einsum":
        labels = node.attrs["labels"]
        output = tuple(node.attrs["output"])
        dims = label_dims(node)
        all_labels = sorted(dims)
        reduced = [label for label in all_labels if label not in output]
        if output:
            lines.append("    std::size_t rem=flat;")
        for label in reversed(output):
            dim = dims[label]
            lines += [f"    const std::size_t l{label}=rem%{dim};", f"    rem/={dim};"]
        lines.append("    double sum=0.0;")
        indent = "    "
        for label in reduced:
            dim = dims[label]
            lines.append(
                f"{indent}for(std::size_t l{label}=0;l{label}<{dim};++l{label}){{"
            )
            indent += "  "
        factors = []
        for i, (source, source_labels) in enumerate(
            zip(node.inputs, labels, strict=True)
        ):
            factors.append(f"a{i}[{flat_index(tuple(source_labels), source.spec)}]")
        product = factors[0]
        for factor in factors[1:]:
            product = f"__dmul_rn({product},{factor})"
        lines.append(f"{indent}sum=__dadd_rn(sum,{product});")
        for _ in reduced:
            indent = indent[:-2]
            lines.append(f"{indent}}}")
        coefficient = fraction_literal(node.attrs["coefficient"])
        lines += [
            f"    const double value=__dmul_rn({coefficient},sum);",
            f"    out[flat]=generativeqc_tensor::finite(value,error,{diagnostic_node});",
        ]
    elif node.op == "slice":
        source = node.inputs[0]
        ranges = tuple(node.attrs["ranges"])
        rank = len(node.spec.indices)
        if len(ranges) != rank:
            raise ValueError("runtime RCCSD CUDA slice rank mismatch")
        if rank:
            lines.append("    std::size_t rem=flat;")
        coords = [""] * rank
        for axis in reversed(range(rank)):
            dim = dim_expr(node.spec.indices[axis])
            lines += [
                f"    const std::size_t c{axis}=rem%{dim};",
                f"    rem/={dim};",
            ]
            coords[axis] = (
                f"(c{axis}+{runtime_bound(ranges[axis][0], source.spec.indices[axis])})"
            )
        source_index = flat_coords(coords, source.spec)
        lines += [
            f"    const double value=a0[{source_index}];",
            f"    out[flat]=generativeqc_tensor::finite(value,error,{diagnostic_node});",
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
        if rank:
            lines.append("    std::size_t rem=flat;")
        coords = [""] * rank
        for target_axis in reversed(range(rank)):
            dim = dim_expr(node.spec.indices[target_axis])
            lines += [
                f"    const std::size_t c{target_axis}=rem%{dim};",
                f"    rem/={dim};",
            ]
            coords[target_axis] = f"c{target_axis}"
        source_coords = list(coords)
        source_coords[axis] = f"(c{axis}-{offset})"
        source_index = flat_coords(source_coords, source.spec)
        lines += [
            f"    if(c{axis}<{offset} || c{axis}>={offset}+{source_dim}){{",
            "      out[flat]=0.0;",
            "    }else{",
            f"      const double value=a0[{source_index}];",
            f"      out[flat]=generativeqc_tensor::finite(value,error,{diagnostic_node});",
            "    }",
        ]
    elif node.op == "transpose":
        source = node.inputs[0]
        rank = len(node.spec.indices)
        axes = tuple(node.attrs["axes"])
        if len(axes) != rank or sorted(axes) != list(range(rank)):
            raise ValueError("invalid native RCCSD CUDA transpose permutation")
        source_coords: list[str | None] = [None] * rank
        if rank:
            lines.append("    std::size_t rem=flat;")
        for axis in reversed(range(rank)):
            dim = dim_expr(node.spec.indices[axis])
            lines += [
                f"    const std::size_t c{axis}=rem%{dim};",
                f"    rem/={dim};",
            ]
        for out_axis, source_axis in enumerate(axes):
            source_coords[source_axis] = f"c{out_axis}"
        if any(coord is None for coord in source_coords):
            raise ValueError("invalid native RCCSD CUDA transpose coordinate map")
        index = typing.cast("list[str]", source_coords)[0] if source_coords else "0"
        for coord, spec_index in zip(
            source_coords[1:], source.spec.indices[1:], strict=True
        ):
            index = f"({index}*{dim_expr(spec_index)}+{coord})"
        lines += [
            f"    const double value=a0[{index}];",
            f"    out[flat]=generativeqc_tensor::finite(value,error,{diagnostic_node});",
        ]
    else:
        raise ValueError(f"unsupported native RCCSD CUDA op {node.op}")
    lines += ["  }", "}"]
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
            and not (
                (prepared_contractions and packed_matrix_gemm(node) is not None)
                or (
                    prepared_contractions
                    and packed_batched_matrix_gemm(node) is not None
                )
            )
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
        gemm = packed_matrix_gemm(node) if prepared_contractions else None
        batch_gemm = packed_batched_matrix_gemm(node) if prepared_contractions else None
        if gemm is not None or batch_gemm is not None:
            assert adapter is not None
            if batch_gemm is not None:
                ta, tb, batch, m, columns, k = batch_gemm
            else:
                assert gemm is not None
                ta, tb, m, columns, k = gemm
                batch = "1"
            slot = len(bindings)
            bindings.append(
                contraction_initializer(
                    adapter,
                    node,
                    dim_expr,
                    transpose=(ta, tb),
                    extents=(batch, m, columns, k),
                    coefficient=fraction_literal(node.attrs["coefficient"]),
                )
            )
            shape_q = "q" if batch_dim else "1"
            lines.append(
                f"  {prepared_contractions}.execute({slot},o,v,{shape_q},s.stream,"
                f"{sources[0]},{sources[1]},{names[number]},s.error);"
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
