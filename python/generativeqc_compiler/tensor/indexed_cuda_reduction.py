"""Bounded runtime-indexed CUDA schedules for pure TensorIR reduction regions.

Only pointwise linear producers, independent reductions, and linear output
composition are admitted. Equations and axis maps come from TensorIR; the
schedule changes traversal and FP64 summation order, not the graph. A caller
must retain its original lowering and independently qualify the tree order.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING

from .cuda_dtype import scalar_type

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from .ir import Node
    from .program import Program
    from .types import Index, TensorSpec


@dataclass(frozen=True)
class IndexedReductionSchedule:
    """Fixed FP64 trees with a bounded, reusable scalar-partial frontier.

    Each scalar uses at most ``maximum_partials`` CTAs followed by one ordered
    tree. Vector outputs use one CTA per output, sharing the traversal of their
    compatible reduction frontiers without materializing pointwise producers.
    No floating-point atomics or device-dependent launch policy are used.
    """

    threads: int = 256
    maximum_partials: int = 256
    scalar_tile_elements: int = 4096

    def __post_init__(self) -> None:
        if type(self.threads) is not int or not 32 <= self.threads <= 1024:
            raise ValueError("reduction threads must be a whole number of CUDA warps")
        if self.threads % 32:
            raise ValueError("reduction threads must be a whole number of CUDA warps")
        for name in ("maximum_partials", "scalar_tile_elements"):
            value = getattr(self, name)
            if type(value) is not int or not 1 <= value <= 65535:
                raise ValueError(f"{name} must be a positive bounded integer")


@dataclass(frozen=True)
class IndexedReductionPlan:
    """A compiler-visible region with distinct output roots and shared seeds."""

    program: Program
    schedule: IndexedReductionSchedule
    roots: tuple[Node, ...]
    frontiers: tuple[tuple[Node, ...], ...]
    inputs: tuple[Node, ...]

    def to_payload(self) -> dict[str, object]:
        nodes = self.program.live_nodes
        return {
            "schema": "generativeqc.indexed-cuda-reduction.v1",
            "program": self.program.logical_hash,
            "schedule": asdict(self.schedule),
            "roots": [nodes.index(root) for root in self.roots],
            "frontiers": [
                [nodes.index(node) for node in frontier] for frontier in self.frontiers
            ],
            "arithmetic": "fp64-rn-fixed-warp-tree-no-floating-atomics",
            "producer_storage": "streamed",
            "partial_storage": "runtime-tile-count-capped-by-schedule",
        }

    @property
    def identity(self) -> str:
        return hashlib.sha256(
            json.dumps(self.to_payload(), sort_keys=True).encode()
        ).hexdigest()


def plan_indexed_reduction(
    program: Program, schedule: IndexedReductionSchedule | None = None
) -> IndexedReductionPlan:
    """Prove a small linear reduction region; reject unsupported composition.

    Nested reductions, broadcast/index maps, nonlinear producers, precision
    changes, and differently shaped output frontiers require other lowerings.
    Aliased outputs keep a single root and therefore a single evaluation.
    """

    nodes = program.live_nodes
    if any(node.spec.dtype != "float64" for node in nodes):
        raise ValueError("indexed reduction requires an FP64 region")
    roots = tuple(dict.fromkeys(program.outputs.values()))
    frontiers = []

    seen_producers: set[Node] = set()

    def producer(node: Node) -> None:
        if node.op == "input" or node in seen_producers:
            return
        if node.op != "add":
            raise ValueError("indexed reduction requires pointwise linear producers")
        seen_producers.add(node)
        for child in node.inputs:
            if child.spec.shape != node.spec.shape:
                raise ValueError("indexed reduction producer shape mismatch")
            producer(child)

    def output(
        node: Node, frontier: list[Node], root: Node, seen_outputs: set[Node]
    ) -> None:
        if node in seen_outputs:
            return
        if node.spec.shape != root.spec.shape:
            raise ValueError("indexed reduction requires compatible output frontiers")
        seen_outputs.add(node)
        if node.op == "reduce":
            if not node.attrs["axes"]:
                raise ValueError("indexed reduction requires a nonempty reduction")
            producer(node.inputs[0])
            if node not in frontier:
                frontier.append(node)
            return
        if node.op != "add":
            raise ValueError("indexed reduction output must compose reductions")
        for child in node.inputs:
            output(child, frontier, root, seen_outputs)

    for root in roots:
        frontier: list[Node] = []
        output(root, frontier, root, set())
        if not root.spec.indices and root.op != "reduce":
            raise ValueError("scalar partials require a single reduction root")
        frontiers.append(tuple(frontier))
    return IndexedReductionPlan(
        program,
        schedule or IndexedReductionSchedule(),
        roots,
        tuple(frontiers),
        tuple(node for node in nodes if node.op == "input"),
    )


def emit_indexed_reduction_cuda(
    plan: IndexedReductionPlan,
    prefix: str,
    *,
    dimension: Callable[[Index], str],
    parameters: tuple[str, ...],
    input_bindings: Mapping[str, str],
    state_type: str,
    output_type: str,
) -> tuple[str, str, str]:
    """Emit kernels/runner, bounded arena sizing, and exact launch-count code.

    The caller binds positive symbolic dimensions and stream-owned storage;
    input storage must not overlap the output/partial arena. Partial
    scratch is reused after each scalar drain on that same stream; publication
    remains the caller's responsibility. Counts describe actual launches,
    not the number of logical TensorIR nodes.
    """

    schedule = plan.schedule
    nodes = plan.program.live_nodes
    input_numbers = {node: number for number, node in enumerate(plan.inputs)}
    root_numbers = {node: number for number, node in enumerate(plan.roots)}
    warp_count = schedule.threads // 32
    dimensions = ",".join(f"std::size_t {name}" for name in parameters)
    argument_names = ",".join(parameters)

    def size(spec: TensorSpec) -> str:
        return "*".join(f"({dimension(index)})" for index in spec.indices) or "1"

    def checked_size(spec: TensorSpec) -> str:
        return (
            "checked_product({"
            + ",".join(dimension(index) for index in spec.indices)
            + "})"
            if spec.indices
            else "1"
        )

    partial_capacity = "0"
    for root, frontier in zip(plan.roots, plan.frontiers, strict=True):
        if not root.spec.indices:
            extent = checked_size(frontier[0].inputs[0].spec)
            blocks = f"{prefix}_partial_blocks({extent})"
            partial_capacity = (
                f"std::max<std::size_t>({partial_capacity},({blocks}>1?{blocks}:0))"
            )

    def _prod_expr(dims: Sequence[str]) -> str:
        return "*".join(f"({dim})" for dim in dims) if dims else "1"

    def _coalesce_spans(
        spec: TensorSpec, axes: tuple[int, ...]
    ) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
        """Group consecutive retained and reduction axes into contiguous spans.

        Returns ``(retained_spans, reduction_spans)``, where each entry is
        ``(span_extent_expr, trailing_stride_expr)`` ordered from outermost to
        innermost span in row-major tensor layout.
        """
        axes_set = set(axes)
        dim_exprs = [dimension(index) for index in spec.indices]
        ndim = len(dim_exprs)
        retained_spans: list[tuple[str, str]] = []
        reduction_spans: list[tuple[str, str]] = []
        pos = 0
        while pos < ndim:
            is_red = pos in axes_set
            end = pos + 1
            while end < ndim and (end in axes_set) == is_red:
                end += 1
            span_ext = _prod_expr(dim_exprs[pos:end])
            trail_stride = _prod_expr(dim_exprs[end:])
            target = reduction_spans if is_red else retained_spans
            target.append((span_ext, trail_stride))
            pos = end
        return retained_spans, reduction_spans

    def _emit_span_offset(
        flat_var: str,
        spans: list[tuple[str, str]],
        var_prefix: str,
        hoist_indent: str,
        inner_indent: str,
    ) -> tuple[list[str], list[str], str]:
        """Decode a flat index across contiguous spans with minimal div/mul.

        Returns ``(hoisted_stmts, inner_stmts, offset_expr)``. Span extents and
        non-unit trailing strides are hoisted into ``hoisted_stmts`` so inner
        reduction loops never recompute symbolic extent products. Uses
        quotient-remainder subtraction (``rem = cur - q * ext``) so no modulo
        instructions are emitted, and emits zero divisions for any single-span
        (contiguous prefix/suffix/full) layout.
        """
        if not spans:
            return [], [], "0"
        if len(spans) == 1:
            _, stride = spans[0]
            if stride == "1":
                return [], [], flat_var
            st_var = f"{var_prefix}_s0"
            return (
                [f"{hoist_indent}const std::size_t {st_var}={stride};"],
                [],
                f"({flat_var}*{st_var})",
            )
        hoisted: list[str] = []
        stmts: list[str] = []
        terms: list[str] = []
        cur = flat_var
        for idx in range(len(spans) - 1, 0, -1):
            span_ext, stride = spans[idx]
            ext_var = f"{var_prefix}_e{idx}"
            q_var = f"{var_prefix}_q{idx}"
            r_var = f"{var_prefix}_r{idx}"
            hoisted.append(f"{hoist_indent}const std::size_t {ext_var}={span_ext};")
            stmts.append(f"{inner_indent}const std::size_t {q_var}={cur}/{ext_var};")
            stmts.append(
                f"{inner_indent}const std::size_t {r_var}={cur}-{q_var}*{ext_var};"
            )
            if stride == "1":
                terms.append(r_var)
            else:
                st_var = f"{var_prefix}_s{idx}"
                hoisted.append(f"{hoist_indent}const std::size_t {st_var}={stride};")
                terms.append(f"({r_var}*{st_var})")
            cur = q_var
        _, outer_stride = spans[0]
        if outer_stride == "1":
            terms.append(cur)
        else:
            st0 = f"{var_prefix}_s0"
            hoisted.append(f"{hoist_indent}const std::size_t {st0}={outer_stride};")
            terms.append(f"({cur}*{st0})")
        return hoisted, stmts, "+".join(reversed(terms))

    def _linear_stmts(
        node: Node,
        leaves: Mapping[Node, str],
        var_prefix: str,
        indent: str,
    ) -> tuple[list[str], str]:
        """Emit linear DAG with shared-node CSE and exact ±1 coefficient elision."""
        # Count local uses inside the linear DAG to CSE multi-use interior nodes.
        dag_uses: dict[Node, int] = {}

        def _count(cur: Node) -> None:
            if cur in leaves:
                return
            dag_uses[cur] = dag_uses.get(cur, 0) + 1
            if dag_uses[cur] == 1:
                for child in cur.inputs:
                    _count(child)

        _count(node)
        stmts: list[str] = []
        memo: dict[Node, str] = {}

        def _build(cur: Node) -> str:
            if cur in leaves:
                return leaves[cur]
            if cur in memo:
                return memo[cur]
            terms = []
            for child, coefficient in zip(
                cur.inputs, cur.attrs["coefficients"], strict=True
            ):
                child_expr = _build(child)
                if coefficient == (1, 1):
                    terms.append(child_expr)
                elif coefficient == (-1, 1):
                    terms.append(f"(-({child_expr}))")
                else:
                    factor = scalar_type("float64").literal(coefficient)
                    terms.append(f"__dmul_rn({factor},{child_expr})")
            expression = terms[0]
            for term in terms[1:]:
                expression = f"__dadd_rn({expression},{term})"
            checked = (
                f"generativeqc_tensor::finite({expression},error,{nodes.index(cur)})"
            )
            if dag_uses.get(cur, 0) > 1:
                tmp = f"{var_prefix}_t{len(memo)}"
                stmts.append(f"{indent}const double {tmp}={checked};")
                memo[cur] = tmp
                return tmp
            return checked

        return stmts, _build(node)

    def contribution(
        node: Node, reduction_id: int
    ) -> tuple[list[str], list[str], str, str]:
        """Emit hoisted output-base setup, per-element body, value expr, and extent."""
        source = node.inputs[0]
        axes = tuple(sorted(node.attrs["axes"]))
        retained_spans, reduction_spans = _coalesce_spans(source.spec, axes)
        outer_stmts: list[str] = []
        out_hoist, out_stmts, out_expr = _emit_span_offset(
            "output_index", retained_spans, f"ob_{reduction_id}", "    ", "    "
        )
        outer_stmts.extend(out_hoist)
        outer_stmts.extend(out_stmts)
        has_out_base = out_expr != "0"
        if has_out_base:
            outer_stmts.append(
                f"    const std::size_t out_base_{reduction_id}={out_expr};"
            )
        red_hoist, inner_stmts, red_expr = _emit_span_offset(
            "reduction_index", reduction_spans, f"rb_{reduction_id}", "    ", "      "
        )
        outer_stmts.extend(red_hoist)
        if has_out_base and red_expr != "0":
            addr_expr = f"out_base_{reduction_id}+{red_expr}"
        elif has_out_base:
            addr_expr = f"out_base_{reduction_id}"
        else:
            addr_expr = red_expr
        addr_var = f"addr_{reduction_id}"
        inner_stmts.append(f"      const std::size_t {addr_var}={addr_expr};")
        leaves = {
            seed: f"input_{number}[{addr_var}]"
            for seed, number in input_numbers.items()
        }
        lin_stmts, expr = _linear_stmts(source, leaves, f"lin_{reduction_id}", "      ")
        inner_stmts.extend(lin_stmts)
        extent = _prod_expr([dimension(source.spec.indices[axis]) for axis in axes])
        return outer_stmts, inner_stmts, expr, extent

    input_arguments = [
        f"const double* input_{number}" for number in range(len(plan.inputs))
    ]
    signature = ",".join([*input_arguments, "double* output", dimensions, "int* error"])
    bound_inputs = ",".join(input_bindings[node.attrs["name"]] for node in plan.inputs)
    kernels = []
    allocations = [f"  double* partials=arena; std::size_t cursor={partial_capacity};"]
    launches = []
    launch_counts = []
    materialized = []
    reads = []
    writes = []
    summands = []
    required = partial_capacity
    for group, (root, frontier) in enumerate(
        zip(plan.roots, plan.frontiers, strict=True)
    ):
        scalar = not root.spec.indices
        output_count = size(root.spec)
        allocations += [
            f"  double* output_{group}=arena+cursor;",
            f"  cursor=checked_add(cursor,{checked_size(root.spec)});",
        ]
        required = f"checked_add({required},{checked_size(root.spec)})"
        writes.append(checked_size(root.spec))
        for reduction in frontier:
            summands.append(checked_size(reduction.inputs[0].spec))
            # Match _linear_stmts() CSE: each shared interior add node is
            # evaluated once, while each direct leaf input occurrence emits one
            # indexed load.
            seen_interior: set[Node] = set()

            def input_count(node: Node, _seen: set[Node] = seen_interior) -> int:
                if node.op == "input":
                    return 1
                if node in _seen:
                    return 0
                _seen.add(node)
                return sum(input_count(child, _seen) for child in node.inputs)

            reads.extend(
                [checked_size(reduction.inputs[0].spec)]
                * input_count(reduction.inputs[0])
            )
        lines = [
            f"__global__ void {prefix}_group_{group}({signature}){{",
            f"  __shared__ double shared[{len(frontier)}][{warp_count}];",
            "  const unsigned lane=threadIdx.x&31,warp=threadIdx.x>>5;",
        ]
        if scalar:
            lines.append("  {")
        else:
            lines.append(
                f"  for(std::size_t output_index=blockIdx.x;output_index<{output_count};output_index+=gridDim.x){{"
            )
        expressions = [contribution(node, idx) for idx, node in enumerate(frontier)]
        for reduction, (outer_stmts, inner_stmts, expression, extent) in enumerate(
            expressions
        ):
            first = (
                "std::size_t(blockIdx.x)*blockDim.x+threadIdx.x"
                if scalar
                else "threadIdx.x"
            )
            stride = "std::size_t(blockDim.x)*gridDim.x" if scalar else "blockDim.x"
            lines += [
                *outer_stmts,
                f"    const std::size_t extent_{reduction}={extent};",
                f"    double value_{reduction}=0.0;",
                f"    for(std::size_t reduction_index={first};reduction_index<extent_{reduction};reduction_index+={stride}){{",
                *inner_stmts,
                f"      value_{reduction}=__dadd_rn(value_{reduction},{expression});",
                "    }",
                "    for(unsigned offset=16;offset;offset>>=1)",
                f"      value_{reduction}=__dadd_rn(value_{reduction},__shfl_down_sync(0xffffffffu,value_{reduction},offset));",
                f"    if(lane==0) shared[{reduction}][warp]=value_{reduction};",
            ]
        lines += ["    __syncthreads();", "    if(warp==0){"]
        for reduction in range(len(frontier)):
            lines += [
                f"      value_{reduction}=lane<{warp_count}?shared[{reduction}][lane]:0.0;",
                "      for(unsigned offset=16;offset;offset>>=1)",
                f"        value_{reduction}=__dadd_rn(value_{reduction},__shfl_down_sync(0xffffffffu,value_{reduction},offset));",
                f"      if(lane==0) value_{reduction}=generativeqc_tensor::finite(value_{reduction},error,{nodes.index(frontier[reduction])});",
            ]
        out_lin_stmts, result = _linear_stmts(
            root,
            {node: f"value_{reduction}" for reduction, node in enumerate(frontier)},
            "out_lin",
            "        ",
        )
        address = "blockIdx.x" if scalar else "output_index"
        if out_lin_stmts:
            lines += [
                "      if(lane==0){",
                *out_lin_stmts,
                f"        output[{address}]={result};",
                "      }",
            ]
        else:
            lines.append(f"      if(lane==0) output[{address}]={result};")
        lines += [
            "    }",
            "    __syncthreads();",
            "  }",
            "}",
        ]
        kernels.append("\n".join(lines))
        if scalar:
            extent = expressions[0][3]
            launches += [
                f"  const auto blocks_{group}={prefix}_partial_blocks({extent});",
                f"  {prefix}_group_{group}<<<blocks_{group},{schedule.threads},0,state.stream>>>({bound_inputs},blocks_{group}>1?partials:output_{group},{argument_names},state.error);",
                "  generativeqc_tensor::cuda_check(cudaGetLastError());",
                f"  if(blocks_{group}>1){{",
                f"    {prefix}_drain<<<1,{schedule.threads},0,state.stream>>>(partials,blocks_{group},output_{group},state.error);",
                "    generativeqc_tensor::cuda_check(cudaGetLastError());",
                "  }",
            ]
            launch_counts.append(f"1+({prefix}_partial_blocks({extent})>1)")
            temporary = f"({prefix}_partial_blocks({extent})>1?{prefix}_partial_blocks({extent}):0)"
            materialized.append(temporary)
            reads.append(temporary)
            writes.append(temporary)
            summands.append(temporary)
        else:
            launches += [
                f"  {prefix}_group_{group}<<<generativeqc_tensor::blocks({output_count},1),{schedule.threads},0,state.stream>>>({bound_inputs},output_{group},{argument_names},state.error);",
                "  generativeqc_tensor::cuda_check(cudaGetLastError());",
            ]
            launch_counts.append("1")
    drain = f"""__global__ void {prefix}_drain(const double* partials,std::size_t count,double* output,int* error){{
  __shared__ double shared[{warp_count}];
  double value=0.0;
  for(std::size_t index=threadIdx.x;index<count;index+=blockDim.x)
    value=__dadd_rn(value,partials[index]);
  for(unsigned offset=16;offset;offset>>=1)
    value=__dadd_rn(value,__shfl_down_sync(0xffffffffu,value,offset));
  const unsigned lane=threadIdx.x&31,warp=threadIdx.x>>5;
  if(lane==0) shared[warp]=value;
  __syncthreads();
  if(warp==0){{
    value=lane<{warp_count}?shared[lane]:0.0;
    for(unsigned offset=16;offset;offset>>=1)
      value=__dadd_rn(value,__shfl_down_sync(0xffffffffu,value,offset));
    if(lane==0) output[0]=generativeqc_tensor::finite(value,error,0);
  }}
}}"""
    helper = f"""inline unsigned {prefix}_partial_blocks(std::size_t count){{
  const auto tiles=count/{schedule.scalar_tile_elements}+(count%{schedule.scalar_tile_elements}!=0);
  return static_cast<unsigned>(std::min<std::size_t>({schedule.maximum_partials},tiles));
}}
inline std::size_t {prefix}_arena_elements({dimensions}){{return {required};}}
inline std::size_t {prefix}_kernel_count({dimensions}){{return {"+".join(launch_counts)};}}
inline constexpr const char* {prefix}_schedule_identity="{plan.identity}";"""
    for name, terms in (
        ("materialized_elements", materialized),
        ("value_reads", reads),
        ("value_writes", writes),
        ("reduction_summands", summands),
    ):
        count = "0"
        for term in terms:
            count = f"checked_add({count},{term})"
        helper += (
            f"\ninline std::size_t {prefix}_{name}({dimensions}){{return {count};}}"
        )
    returned = ",".join(
        f"output_{root_numbers[root]}" for root in plan.program.outputs.values()
    )
    runner = [
        f"static {output_type} run_{prefix}({state_type}& state){{",
        *(f"  const auto {name}=state.{name};" for name in parameters),
        "  auto* arena=state.response_arena;",
        *allocations,
        *launches,
        f"  return {{{returned}}};",
        "}",
    ]
    return "\n".join([*kernels, drain, *runner]), helper, plan.identity
