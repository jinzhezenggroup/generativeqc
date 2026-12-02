"""Build-only FP64 CUDA lowering for full-range, runtime-sized affine tensors.

All scheduling and optimization decisions (CSE, elementwise/epilogue fusion,
multi-RHS invariance, shared-memory matrix and point/AO tiling, register-budget
splitting, and partitioned liveness/cross-size arena reuse) are owned by the
composable PassManager pipeline in ``affine_passes.py``. This module emits
checked CUDA kernels and launchers directly from ``AffineProgramSchedule``.
"""

from __future__ import annotations

import re
import typing
from dataclasses import replace
from fractions import Fraction

from .affine_passes import (
    AFFINE_BASELINE_POLICY,
    AffineProgramSchedule,
    AffineSchedulePolicy,
    matrix_axes,
    matrix_extents,
    plan_affine_schedule,
)

if typing.TYPE_CHECKING:
    from collections.abc import Mapping

    from .ir import Node
    from .program import Program


_TILE = 16
# Retain internal aliases for existing compiler/test callers.
_matrix_axes = matrix_axes
_matrix_extents = matrix_extents


def _authenticated_inputs(
    programs: Mapping[str, Program], selected: Mapping[str, tuple[str, ...]] | None
) -> Mapping[str, tuple[str, ...]]:
    """Validate caller-owned finite checks before using them for work or emission."""
    if selected is None:
        return {}
    for key, names in selected.items():
        if key not in programs or set(names) - {
            node.attrs["name"] for node in programs[key].nodes if node.op == "input"
        }:
            raise ValueError(
                "authenticated affine input references an unknown map or input"
            )
    return selected


def _resolve_cuda_policy(
    *,
    schedule: AffineSchedulePolicy | None,
    cse: bool | None,
    fuse_elementwise: bool | None,
    fuse_contraction_epilogues: bool | None,
    parallel_scalar_reduction: bool | None,
    parallel_output_reduction: bool | None,
    tiled_matrix_products: bool | None,
    reuse_intermediate_storage: bool | None,
    cross_size_arena_reuse: bool | None,
    inplace_add: bool | None,
    interleave_epilogue_reductions: bool | None,
    fuse_io: bool | None,
    has_right_inputs: bool,
) -> AffineSchedulePolicy:
    """Resolve an explicit AffineSchedulePolicy and optional keyword overrides."""
    if schedule is not None and not isinstance(schedule, AffineSchedulePolicy):
        raise TypeError("schedule must be an AffineSchedulePolicy or None")
    base = AFFINE_BASELINE_POLICY if schedule is None else schedule
    updates: dict[str, bool] = {}
    for key, value in (
        ("cse", cse),
        ("fuse_elementwise", fuse_elementwise),
        ("fuse_contraction_epilogues", fuse_contraction_epilogues),
        ("parallel_scalar_reduction", parallel_scalar_reduction),
        ("parallel_output_reduction", parallel_output_reduction),
        ("tiled_matrix_products", tiled_matrix_products),
        ("reuse_intermediate_storage", reuse_intermediate_storage),
        ("cross_size_arena_reuse", cross_size_arena_reuse),
        ("inplace_add", inplace_add),
        ("interleave_epilogue_reductions", interleave_epilogue_reductions),
        ("fuse_io", fuse_io),
    ):
        if value is not None:
            updates[key] = value
    if has_right_inputs:
        effective_fuse_io = updates.get("fuse_io", base.fuse_io)
        if not effective_fuse_io:
            if fuse_io is False:
                raise ValueError("right lanes require fused I/O")
            updates["fuse_io"] = True
    return replace(base, **updates) if updates else base


def emit_affine_work(
    programs: Mapping[str, Program],
    *,
    namespace: str,
    extents: Mapping[str, str],
    tiled_matrix_products: bool | None = None,
    authenticated_inputs: Mapping[str, tuple[str, ...]] | None = None,
    schedule: AffineSchedulePolicy | None = None,
    cse: bool | None = None,
) -> str:
    """Count scheduled scalar term visits, including AD primal validation.

    When ``schedule`` or ``cse`` is supplied, work is counted on the exact
    post-CSE program and matrix-tiling admission used by the emitter so work
    receipts stay aligned with the executed kernels.
    """
    if not programs or any(
        not re.fullmatch(r"[A-Za-z_]\w*", value)
        for value in (namespace, *programs, *extents.values())
    ):
        raise ValueError(
            "affine work requires nonempty identifier-named programs/extents"
        )
    if schedule is not None and not isinstance(schedule, AffineSchedulePolicy):
        raise TypeError("schedule must be an AffineSchedulePolicy or None")
    base = AFFINE_BASELINE_POLICY if schedule is None else schedule
    effective_tiled = (
        base.tiled_matrix_products
        if tiled_matrix_products is None
        else tiled_matrix_products
    )
    effective_cse = base.cse if cse is None else cse
    effective_policy = replace(
        base,
        cse=effective_cse,
        tiled_matrix_products=effective_tiled,
        reuse_intermediate_storage=False,
        cross_size_arena_reuse=False,
        inplace_add=False,
        tiled_ao_adjoints=False,
    )
    authenticated_inputs = _authenticated_inputs(programs, authenticated_inputs)
    text = [
        f"namespace {namespace} {{",
        "inline bool add_work(std::size_t& total, std::initializer_list<std::size_t> factors) {",
        " std::size_t term = 1;",
        " for (auto factor : factors) {",
        "  if (factor && term > std::numeric_limits<std::size_t>::max() / factor) return false;",
        "  term *= factor;",
        " }",
        " if (total > std::numeric_limits<std::size_t>::max() - term) return false;",
        " total += term; return true;",
        "}",
    ]
    for name, program in programs.items():
        plan = plan_affine_schedule(
            program,
            name=name,
            extents=extents,
            backend="cuda",
            policy=effective_policy,
            authenticated_inputs=authenticated_inputs.get(name, ()),
        )
        tiled_arg = ", std::size_t& tiled" if effective_tiled else ""
        reset_tiled = " tiled = 0;" if effective_tiled else ""
        text.append(
            f"inline bool work_{name}(Extents shape, std::size_t& terms{tiled_arg}) {{ terms = 0;{reset_tiled}"
        )
        for node in plan.nodes:
            if node.op == "input" and node.attrs["name"] in authenticated_inputs.get(
                name, ()
            ):
                continue
            if node.op == "einsum":
                spaces = {}
                for source, labels in zip(
                    node.inputs, node.attrs["labels"], strict=True
                ):
                    spaces.update(zip(labels, source.spec.indices, strict=True))
                indices = spaces.values()
            elif node.op == "reduce":
                indices = node.inputs[0].spec.indices
            else:
                indices = node.spec.indices
            factors = [f"shape.{extents[index.space.name]}" for index in indices]
            matrix = plan.matrix_tiles.get(node) if effective_tiled else None
            if matrix is not None:
                text.append(" { std::size_t batch{}, rows{}, columns{}, inner{};")
                for name_, axes in zip(
                    ("batch", "rows", "columns", "inner"), matrix.axes, strict=True
                ):
                    dimensions = matrix_extents(
                        node, tuple((axis,) for axis in axes), extents
                    )
                    text.append(
                        f"  if (!add_work({name_}, {{{', '.join(dimensions)}}})) return false;"
                    )
                text.extend(
                    [
                        "  if (use_matrix_tiles(rows, columns, inner)) {",
                        "   if (!add_work(tiled, {batch, matrix_tile_count(rows), matrix_tile_count(columns),",
                        "                        matrix_tile_count(inner), matrix_tile, matrix_tile, matrix_tile}) ||",
                        "       !add_work(terms, {batch, rows, columns})) return false;",
                        "  } else",
                    ]
                )
            text.append(
                " if (!add_work(terms, {" + ", ".join(factors) + "})) return false;"
            )
            if matrix is not None:
                text.append(" }")
        text.append(" return true; }")
    text.append("}")
    return "\n".join(text)


def plan_affine_cuda_programs(
    programs: Mapping[str, Program],
    *,
    extents: Mapping[str, str],
    schedule: AffineSchedulePolicy | None = None,
    cse: bool | None = None,
    fuse_elementwise: bool | None = None,
    fuse_contraction_epilogues: bool | None = None,
    parallel_scalar_reduction: bool | None = None,
    parallel_output_reduction: bool | None = None,
    tiled_matrix_products: bool | None = None,
    reuse_intermediate_storage: bool | None = None,
    cross_size_arena_reuse: bool | None = None,
    inplace_add: bool | None = None,
    interleave_epilogue_reductions: bool | None = None,
    first_outputs: Mapping[str, tuple[str, ...]] | None = None,
    symmetric_outputs: Mapping[str, tuple[str, ...]] | None = None,
    authenticated_inputs: Mapping[str, tuple[str, ...]] | None = None,
    fuse_io: bool | None = None,
    right_inputs: Mapping[str, tuple[str, ...]] | None = None,
    tiled_ao_adjoints: tuple[str, ...] = (),
) -> dict[str, AffineProgramSchedule]:
    """Run the composable affine middle-end pass pipeline for a map of programs."""
    first_outputs = first_outputs or {}
    if first_outputs.keys() - programs.keys():
        raise ValueError("affine evaluation order references an unknown program")
    symmetric_outputs = symmetric_outputs or {}
    if symmetric_outputs.keys() - programs.keys():
        raise ValueError("affine symmetric publication references an unknown program")
    authenticated_inputs = _authenticated_inputs(programs, authenticated_inputs)
    right_inputs = _authenticated_inputs(programs, right_inputs)
    if set(tiled_ao_adjoints) - programs.keys():
        raise ValueError("AO adjoint tiles reference an unknown program")

    policy = _resolve_cuda_policy(
        schedule=schedule,
        cse=cse,
        fuse_elementwise=fuse_elementwise,
        fuse_contraction_epilogues=fuse_contraction_epilogues,
        parallel_scalar_reduction=parallel_scalar_reduction,
        parallel_output_reduction=parallel_output_reduction,
        tiled_matrix_products=tiled_matrix_products,
        reuse_intermediate_storage=reuse_intermediate_storage,
        cross_size_arena_reuse=cross_size_arena_reuse,
        inplace_add=inplace_add,
        interleave_epilogue_reductions=interleave_epilogue_reductions,
        fuse_io=fuse_io,
        has_right_inputs=bool(right_inputs),
    )

    if tiled_ao_adjoints and (
        set(tiled_ao_adjoints) - right_inputs.keys()
        or not (policy.fuse_elementwise and policy.fuse_contraction_epilogues)
    ):
        raise ValueError("AO adjoint tiles require right-batched contraction epilogues")

    plans: dict[str, AffineProgramSchedule] = {}
    for name, program in sorted(programs.items()):
        strict_ao = name in tiled_ao_adjoints
        program_policy = (
            replace(policy, tiled_ao_adjoints=True) if strict_ao else policy
        )
        plans[name] = plan_affine_schedule(
            program,
            name=name,
            extents=extents,
            backend="cuda",
            policy=program_policy,
            first_outputs=first_outputs.get(name, ()),
            symmetric_outputs=symmetric_outputs.get(name, ()),
            authenticated_inputs=authenticated_inputs.get(name, ()),
            right_inputs=right_inputs.get(name, ()),
            strict_ao_tiles=strict_ao,
        )
    return plans


def emit_affine_cuda(
    programs: Mapping[str, Program],
    *,
    namespace: str,
    extents: Mapping[str, str],
    schedule: AffineSchedulePolicy | None = None,
    cse: bool | None = None,
    fuse_elementwise: bool | None = None,
    fuse_contraction_epilogues: bool | None = None,
    parallel_scalar_reduction: bool | None = None,
    parallel_output_reduction: bool | None = None,
    tiled_matrix_products: bool | None = None,
    reuse_intermediate_storage: bool | None = None,
    cross_size_arena_reuse: bool | None = None,
    inplace_add: bool | None = None,
    interleave_epilogue_reductions: bool | None = None,
    first_outputs: Mapping[str, tuple[str, ...]] | None = None,
    symmetric_outputs: Mapping[str, tuple[str, ...]] | None = None,
    authenticated_inputs: Mapping[str, tuple[str, ...]] | None = None,
    fuse_io: bool | None = None,
    right_inputs: Mapping[str, tuple[str, ...]] | None = None,
    tiled_ao_adjoints: tuple[str, ...] = (),
) -> str:
    """Emit checked borrowed-arena CUDA launchers driven by composable passes.

    Accepts either a declarative ``AffineSchedulePolicy`` (such as
    ``AFFINE_STANDARD_CUDA_POLICY``) or individual optimization flags, all of
    which compose cleanly through ``affine_passes.plan_affine_schedule``:
    - Exact CSE preserving AD primal ``program.definitions``.
    - Single-consumer elementwise and contraction-epilogue fusion.
    - Multi-RHS invariance partitioning and strided lane batching.
    - Shared-memory 2D matrix product tiling and point/AO adjoint tiling.
    - Target-budget register/accumulator-group splitting.
    - Partitioned liveness + cross-size symbolic arena reuse and in-place ``add``.
    - Coalesced panel I/O with runtime alias serialization.
    """
    identifiers = (namespace, *programs, *extents.values())
    if not programs or any(
        not re.fullmatch(r"[A-Za-z_]\w*", value) for value in identifiers
    ):
        raise ValueError(
            "affine CUDA requires nonempty, identifier-named programs/extents"
        )

    plans = plan_affine_cuda_programs(
        programs,
        extents=extents,
        schedule=schedule,
        cse=cse,
        fuse_elementwise=fuse_elementwise,
        fuse_contraction_epilogues=fuse_contraction_epilogues,
        parallel_scalar_reduction=parallel_scalar_reduction,
        parallel_output_reduction=parallel_output_reduction,
        tiled_matrix_products=tiled_matrix_products,
        reuse_intermediate_storage=reuse_intermediate_storage,
        cross_size_arena_reuse=cross_size_arena_reuse,
        inplace_add=inplace_add,
        interleave_epilogue_reductions=interleave_epilogue_reductions,
        first_outputs=first_outputs,
        symmetric_outputs=symmetric_outputs,
        authenticated_inputs=authenticated_inputs,
        fuse_io=fuse_io,
        right_inputs=right_inputs,
        tiled_ao_adjoints=tiled_ao_adjoints,
    )

    sample_policy = next(iter(plans.values())).policy
    target = sample_policy.target
    any_fuse_io = any(plan.policy.fuse_io for plan in plans.values())
    any_batched = any(plan.batched for plan in plans.values())
    any_symmetric = any(plan.symmetric_outputs for plan in plans.values())
    any_matrix_tiles = any(plan.policy.tiled_matrix_products for plan in plans.values())
    any_ao_tiles = any(plan.ao_tiles for plan in plans.values())

    if any_ao_tiles:
        from .cuda_ao_adjoint_tile import AoAdjointTile, emit_ao_tile_support

    fields = sorted(set(extents.values()))
    text = [
        "#pragma once",
        *(["#include <algorithm>"] if any_ao_tiles else []),
        "#include <cuda_runtime.h>",
        "#include <cmath>",
        "#include <cstddef>",
        "#include <initializer_list>",
        "#include <limits>",
        f"namespace {namespace} {{",
        "struct Extents { "
        + " ".join(f"std::size_t {field};" for field in fields)
        + " };",
        """
inline bool extent_product(std::initializer_list<std::size_t> dimensions, std::size_t& size) {
  size = 1;
  for (auto extent : dimensions) {
    if (extent && size > std::numeric_limits<std::size_t>::max() / extent) return false;
    size *= extent;
  }
  return size <= std::numeric_limits<std::size_t>::max() / sizeof(double);
}
inline bool reserve_slot(std::initializer_list<std::size_t> capacities,
                         std::size_t& offset, std::size_t& elements) {
  std::size_t size = 0;
  for (auto candidate : capacities)
    if (candidate > size) size = candidate;
  offset = elements;
  if (size > std::numeric_limits<std::size_t>::max() / sizeof(double) - elements)
    return false;
  elements += size;
  return true;
}
inline unsigned blocks(std::size_t size) {
  return static_cast<unsigned>(size / 128 + (size % 128 != 0) > 65535
                                  ? 65535 : size / 128 + (size % 128 != 0));
}
__global__ void finite_input(const double* input, std::size_t size, int* status) {
  for (std::size_t position = blockIdx.x * blockDim.x + threadIdx.x; position < size;
       position += static_cast<std::size_t>(blockDim.x) * gridDim.x)
    if (!isfinite(input[position])) atomicExch(status, 1);
}
__global__ void publish(const double* input, double* output, std::size_t size, int* status) {
  if (atomicAdd(status, 0)) return;
  for (std::size_t position = blockIdx.x * blockDim.x + threadIdx.x; position < size;
       position += static_cast<std::size_t>(blockDim.x) * gridDim.x)
    output[position] = input[position];
}
""",
    ]
    if any_symmetric:
        text.append("""
__global__ void publish_symmetric(const double* input, double* output, std::size_t size,
                                  std::size_t extent, int* status) {
  if (atomicAdd(status, 0)) return;
  for (std::size_t position = blockIdx.x * blockDim.x + threadIdx.x; position < size;
       position += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
    const auto row = position / extent, column = position % extent;
    output[position] = input[row <= column ? position : column * extent + row];
  }
}
""")
    if any_fuse_io:
        text.append("""
struct IoPanel {
  const double* input;
  double* output;
  std::size_t size, square_extent{}, input_stride{}, output_stride{};
  unsigned block_end{};
};
template <unsigned Count> struct IoPanels { IoPanel panels[Count]; };

inline bool io_overlap(const double* a, std::size_t an, const double* b, std::size_t bn) {
  const auto x = reinterpret_cast<std::size_t>(a), y = reinterpret_cast<std::size_t>(b);
  return an && bn && (x <= y ? y - x < an * sizeof(double) : x - y < bn * sizeof(double));
}

// Lanes after the first exist only for panels with a right stride.
inline unsigned io_lanes(const IoPanel& panel, unsigned rights) {
  return panel.size && (panel.input_stride || panel.output_stride) ? rights : 1;
}

// One right lane of a panel as an unstrided panel.
inline IoPanel io_lane(IoPanel panel, unsigned right) {
  if (right) {
    panel.input += right * panel.input_stride;
    if (panel.output) panel.output += right * panel.output_stride;
  }
  panel.input_stride = panel.output_stride = 0;
  return panel;
}

// True when a publication lane reads or writes memory written by an earlier
// lane, in panel-major then lane order. Such programs publish serially.
template <unsigned Count>
inline bool io_requires_serial(const IoPanels<Count>& set, unsigned rights) {
  for (unsigned i = 0; i < Count; ++i)
    for (unsigned r = 0; r < io_lanes(set.panels[i], rights); ++r) {
      const auto a = io_lane(set.panels[i], r);
      for (unsigned j = 0; j <= i; ++j) {
        const auto lanes = j == i ? r : io_lanes(set.panels[j], rights);
        for (unsigned s = 0; s < lanes; ++s) {
          const auto b = io_lane(set.panels[j], s);
          if (io_overlap(a.output, a.size, b.output, b.size) ||
              io_overlap(a.output, a.size, b.input, b.size) ||
              io_overlap(a.input, a.size, b.output, b.size))
            return true;
        }
      }
    }
  return false;
}

template <bool Publish, unsigned Count>
__global__ void panel_io(IoPanels<Count> set, int* status) {
  if (Publish && atomicAdd(status, 0)) return;
  unsigned slot = 0, begin = 0;
  while (blockIdx.x >= set.panels[slot].block_end)
    begin = set.panels[slot++].block_end;
  const auto panel = set.panels[slot];
  const auto right = blockIdx.y;
  if (right && !panel.input_stride && !panel.output_stride)
    return;
  const auto* input = panel.input + right * panel.input_stride;
  auto* output = Publish ? panel.output + right * panel.output_stride : nullptr;
  for (auto i = std::size_t(blockIdx.x - begin) * blockDim.x + threadIdx.x; i < panel.size;
       i += std::size_t(blockDim.x) * (panel.block_end - begin)) {
    if constexpr (Publish) {
      const auto n = panel.square_extent;
      const auto source = n && i / n > i % n ? (i % n) * n + i / n : i;
      output[i] = input[source];
    } else if (!isfinite(input[i])) {
      atomicExch(status, 1);
    }
  }
}

template <bool Publish, unsigned Count>
inline cudaError_t launch_panel_io(IoPanels<Count> set, int* status,
                                   cudaStream_t stream, unsigned rights = 1) {
  unsigned width = 0;
  for (auto& panel : set.panels) {
    width += blocks(panel.size);
    panel.block_end = width;
  }
  if (!width) return cudaSuccess;
  if constexpr (Publish) {
    // Callers can alias outputs or make one output the source of another
    // copy, also across right lanes. Preserve the program's publication
    // order, one lane at a time, in that case.
    if (io_requires_serial(set, rights)) {
      for (const auto& panel : set.panels)
        for (unsigned right = 0; right < io_lanes(panel, rights); ++right) {
          auto lane = io_lane(panel, right);
          if (!lane.size) continue;
          lane.block_end = blocks(lane.size);
          panel_io<true, 1><<<lane.block_end, 128, 0, stream>>>(IoPanels<1>{{lane}}, status);
          const auto error = cudaGetLastError();
          if (error != cudaSuccess) return error;
        }
      return cudaSuccess;
    }
  }
  panel_io<Publish, Count><<<dim3(width, rights), 128, 0, stream>>>(set, status);
  return cudaGetLastError();
}
""")
    if any_batched:
        text.append("""
template <unsigned Count> struct LaneStrides { std::size_t offsets[Count]; };
template <unsigned Inputs, unsigned Outputs> struct RightBatch {
  unsigned count{1};
  bool shared_ready{};
  LaneStrides<Inputs> input{};
  LaneStrides<Outputs> output{};
""")
        if any_ao_tiles or tiled_ao_adjoints:
            text.append("  bool tiled_ao{};")
        text.append("};")
    if any_ao_tiles:
        text.append(emit_ao_tile_support(target))

    def product(values: list[str] | tuple[str, ...]) -> str:
        return " * ".join(values) or "1"

    def address(coordinates: list[str], dimensions: list[str] | tuple[str, ...]) -> str:
        expression = "0"
        for coordinate, extent in zip(coordinates, dimensions, strict=True):
            expression = f"({expression} * {extent} + {coordinate})"
        return expression

    def factor(pair: tuple) -> str:
        value = Fraction(*pair)
        return f"({value.numerator}.0 / {value.denominator}.0)"

    if any_matrix_tiles:
        text.append(f"inline constexpr unsigned matrix_tile = {target.matrix_tile};")
        text.append("""
__host__ __device__ inline std::size_t matrix_tile_count(std::size_t extent) {
  return extent / matrix_tile + (extent % matrix_tile != 0);
}
inline bool use_matrix_tiles(std::size_t rows, std::size_t columns, std::size_t inner) {
  return rows >= matrix_tile && columns >= matrix_tile && inner >= matrix_tile;
}
""")

    def matrix_kernel(
        node: Node,
        symbol: str,
        parameters: str,
        axes: tuple,
        node_dims: Mapping[Node, tuple[str, ...]],
        *,
        lane_parameters: str = "",
        lane_binding: str = "",
    ) -> None:
        labels = node.attrs["labels"]
        panel_indices = [index for index, indices in enumerate(labels) if indices]
        lhs, rhs = panel_indices
        extents_by_label = {
            label: dimension
            for operand, operand_labels in zip(node.inputs, labels, strict=True)
            for label, dimension in zip(operand_labels, node_dims[operand], strict=True)
        }

        def addresses(operand_labels: tuple, flattened: tuple[str, ...]) -> str:
            coordinates = {
                label: f"(({coordinate}) / ({product([extents_by_label[tail] for tail in group[index + 1 :]])})) % {extents_by_label[label]}"
                for group, coordinate in zip(axes, flattened, strict=True)
                for index, label in enumerate(group)
            }
            return address(
                [coordinates[label] for label in operand_labels],
                [extents_by_label[label] for label in operand_labels],
            )

        lhs_address = addresses(
            labels[lhs], ("batch", "row", "column_inner", "column_inner")
        )
        rhs_address = addresses(
            labels[rhs], ("batch", "row_inner", "column", "row_inner")
        )
        output_address = addresses(
            node.attrs["output"], ("batch", "row", "column", "0")
        )
        term = " * ".join(
            (
                factor(node.attrs["coefficient"]),
                *(
                    "lhs_tile[lane_row][inner_lane]"
                    if index == lhs
                    else "rhs_tile[inner_lane][lane_column]"
                    if index == rhs
                    else f"operand_{index}[0]"
                    for index in range(len(labels))
                ),
            )
        )
        text.append(f"""
__global__ void {symbol}_matrix(Extents shape, std::size_t tiles, std::size_t rows,
    std::size_t columns, std::size_t inner{parameters}, double* output, int* status{lane_parameters}) {{
  __shared__ double lhs_tile[matrix_tile][matrix_tile + 1];
  __shared__ double rhs_tile[matrix_tile][matrix_tile + 1];
  __shared__ int failed;
  if (!threadIdx.x) failed = atomicAdd(status, 0);
  __syncthreads();
  if (failed) return;
{lane_binding}  const auto lane_row = threadIdx.x / matrix_tile, lane_column = threadIdx.x % matrix_tile;
  const auto row_tiles = matrix_tile_count(rows), column_tiles = matrix_tile_count(columns);
  for (std::size_t tile = blockIdx.x; tile < tiles; tile += gridDim.x) {{
    [[maybe_unused]] const auto batch = tile / row_tiles / column_tiles;
    const auto row = (tile / column_tiles % row_tiles) * matrix_tile + lane_row;
    const auto column = (tile % column_tiles) * matrix_tile + lane_column;
    double sum = 0.0;
    for (std::size_t begin = 0; begin < inner; begin += matrix_tile) {{
      const auto row_inner = begin + lane_row, column_inner = begin + lane_column;
      lhs_tile[lane_row][lane_column] = row < rows && column_inner < inner
          ? operand_{lhs}[{lhs_address}] : 0.0;
      rhs_tile[lane_row][lane_column] = row_inner < inner && column < columns
          ? operand_{rhs}[{rhs_address}] : 0.0;
      __syncthreads();
      const auto valid = inner - begin < matrix_tile ? inner - begin : matrix_tile;
      for (unsigned inner_lane = 0; inner_lane < valid; ++inner_lane)
        sum += {term};
      __syncthreads();
    }}
    if (row < rows && column < columns) {{
      output[{output_address}] = sum;
      if (!isfinite(sum)) atomicExch(status, 1);
    }}
  }}
}}
""")

    for name, plan in plans.items():
        program = plan.program
        nodes = plan.nodes
        positions = plan.positions
        inputs = plan.inputs
        node_dims = plan.node_dims
        symmetric = plan.symmetric_outputs
        authenticated = plan.authenticated_inputs
        batched = plan.batched
        varying = plan.varying
        needed = plan.needed_for_varying
        matrices = plan.matrix_tiles
        cooperative = plan.cooperative_reductions
        absorbed = plan.absorbed
        kernel_inputs = plan.kernel_inputs
        epilogue_splits = plan.epilogue_splits
        ao_tile_specs = plan.ao_tiles
        ao_tile_groups = plan.ao_tile_groups
        program_policy = plan.policy
        program_target = program_policy.target
        ao_tiles_emitted: dict[Node, tuple[str, tuple[int, int]]] = {}

        for index, node in enumerate(nodes):
            if node.op == "input" or node in absorbed:
                continue
            operands = ", ".join(
                f"const double* operand_{number}"
                for number in range(len(kernel_inputs[node]))
            )
            parameters = f", {operands}" if operands else ""
            lane_parameters = ""
            lane_binding = ""
            if batched and node in varying:
                lane_parameters = f", LaneStrides<{len(kernel_inputs[node]) + 1}> lane"
                lane_binding = "".join(
                    f"  operand_{i} += blockIdx.y * lane.offsets[{i}];\n"
                    for i, source in enumerate(kernel_inputs[node])
                    if source in varying
                )
                lane_binding += f"  output += blockIdx.y * lane.offsets[{len(kernel_inputs[node])}];\n"

            if node in matrices:
                matrix_kernel(
                    node,
                    f"{name}_node_{index}",
                    parameters,
                    matrices[node].axes,
                    node_dims,
                    lane_parameters=lane_parameters,
                    lane_binding=lane_binding,
                )

            if node in cooperative:
                spec = cooperative[node]
                coop_threads = spec.threads
                extent = spec.dimensions_by_label[spec.reduced_label]
                text.extend(
                    [
                        f"__global__ void {name}_node_{index}(Extents shape, std::size_t size{parameters}, double* output, int* status{lane_parameters}) {{",
                        " __shared__ int failed;",
                        f" __shared__ double partials[{coop_threads}];",
                        " if (!threadIdx.x) failed = atomicAdd(status, 0);",
                        " __syncthreads(); if (failed) return;",
                        *(lane_binding.splitlines() if lane_binding else ()),
                        " for (std::size_t position = blockIdx.x; position < size; position += gridDim.x) {",
                    ]
                )
                dimensions = node_dims[node]
                coordinates = [f"coordinate_{axis}" for axis in range(len(dimensions))]
                for axis, dimension in enumerate(dimensions):
                    text.append(
                        f" const auto {coordinates[axis]} = (position / ({product(dimensions[axis + 1 :])})) % {dimension};"
                    )
                label_coordinates = dict(
                    zip(spec.output_labels, coordinates, strict=True)
                )
                label_coordinates[spec.reduced_label] = "radial"
                text.extend(
                    [
                        " double sum = 0.0;",
                        f" for (std::size_t radial = threadIdx.x; radial < {extent}; radial += {coop_threads}) {{",
                    ]
                )
                term = " * ".join(
                    [
                        factor(
                            (1, 1) if node.op == "reduce" else node.attrs["coefficient"]
                        ),
                        *(
                            f"operand_{operand}[{address([label_coordinates[label] for label in source_labels], node_dims[source])}]"
                            for operand, (source, source_labels) in enumerate(
                                zip(node.inputs, spec.labels, strict=True)
                            )
                        ),
                    ]
                )
                text.extend(
                    [
                        f"  sum += {term};",
                        " }",
                        " if (!isfinite(sum)) atomicExch(status, 1);",
                        " partials[threadIdx.x] = sum; __syncthreads();",
                        f" for (unsigned stride = {coop_threads // 2}; stride; stride /= 2) {{",
                        "  if (threadIdx.x < stride) partials[threadIdx.x] += partials[threadIdx.x + stride];",
                        "  __syncthreads();",
                        " }",
                        " if (!threadIdx.x) { output[position] = partials[0]; if (!isfinite(partials[0])) atomicExch(status, 1); }",
                        " __syncthreads(); }",
                        "}",
                    ]
                )
                continue

            text.append(
                f"__global__ void {name}_node_{index}(Extents shape, std::size_t size"
                f"{parameters}, double* output, int* status{lane_parameters}) {{\n"
                "  if (atomicAdd(status, 0)) return;\n"
                f"{lane_binding}"
                "  for (std::size_t position = blockIdx.x * blockDim.x + threadIdx.x; position < size;\n"
                "       position += static_cast<std::size_t>(blockDim.x) * gridDim.x) {"
            )
            dimensions = node_dims[node]
            coordinates = [f"coordinate_{axis}" for axis in range(len(dimensions))]
            indexed_dimensions = (
                dimensions
                if node.op in ("einsum", "reduce", "transpose", "broadcast")
                or program_policy.fuse_contraction_epilogues
                else ()
            )
            for axis, extent in enumerate(indexed_dimensions):
                text.append(
                    f"    [[maybe_unused]] const std::size_t {coordinates[axis]} = "
                    f"(position / ({product(dimensions[axis + 1 :])})) % {extent};"
                )
            if node.op in ("constant", "add", "multiply"):
                tile = None
                if node in ao_tile_specs:
                    tile = AoAdjointTile(
                        f"{name}_tile_{index}",
                        kernel_inputs[node],
                        varying,
                        target=program_target,
                    )
                epilogue_begin = len(text)
                split_spec = epilogue_splits.get(node)
                ordered_sums: dict[str, list[tuple[str, str]]] | None = (
                    {} if (split_spec is not None or tile is not None) else None
                )
                local_values = {
                    source: f"operand_{operand}[position]"
                    for operand, source in enumerate(kernel_inputs[node])
                }

                def elementwise(
                    source: Node,
                    root: Node,
                    values: dict[Node, str],
                    positions_map: Mapping[Node, int],
                    dims_map: Mapping[Node, tuple[str, ...]],
                    pointers: dict[Node, str],
                    coords: list[str],
                    sums: dict[str, list[tuple[str, str]]] | None,
                    tile_builder: typing.Any,
                ) -> str:
                    if source in values:
                        if tile_builder is not None and source in pointers:
                            raise ValueError(
                                "unsupported direct operand in tiled AO epilogue"
                            )
                        return values[source]
                    identifier = f"fused_{positions_map[source]}"
                    if source.op in ("einsum", "reduce"):
                        if source.op == "reduce":
                            labels = (tuple(range(len(source.inputs[0].spec.indices))),)
                            output_labels = tuple(
                                axis
                                for axis in labels[0]
                                if axis not in source.attrs["axes"]
                            )
                        else:
                            labels, output_labels = (
                                source.attrs["labels"],
                                source.attrs["output"],
                            )
                        dimensions_by_label = {
                            label: extent
                            for operand, source_labels in zip(
                                source.inputs, labels, strict=True
                            )
                            for label, extent in zip(
                                source_labels, dims_map[operand], strict=True
                            )
                        }
                        label_coordinates = dict(
                            zip(output_labels, coords, strict=True)
                        )
                        reduced = sorted(
                            dimensions_by_label.keys() - label_coordinates.keys()
                        )
                        # Independent same-extent sums can reuse operand loads
                        # while advancing every accumulator in its original
                        # ascending radial order and checking every result.
                        interleave = sums is not None and len(reduced) == 1
                        if not interleave:
                            text.append(f"    double {identifier} = 0.0;")
                        for label in reduced:
                            coordinate = (
                                "inner"
                                if interleave
                                else f"{identifier}_reduction_{label}"
                            )
                            label_coordinates[label] = coordinate
                            if not interleave:
                                text.append(
                                    f"    for (std::size_t {coordinate} = 0; {coordinate} < {dimensions_by_label[label]}; ++{coordinate}) {{"
                                )
                        terms = [
                            factor(
                                (1, 1)
                                if source.op == "reduce"
                                else source.attrs["coefficient"]
                            )
                        ]
                        for operand, source_labels in zip(
                            source.inputs, labels, strict=True
                        ):
                            offset = address(
                                [label_coordinates[label] for label in source_labels],
                                dims_map[operand],
                            )
                            terms.append(f"{pointers[operand]}[{offset}]")
                        term = " * ".join(terms)
                        if tile_builder is not None:
                            if (
                                not interleave
                                or dimensions_by_label[reduced[0]] != "shape.nao"
                            ):
                                raise ValueError(
                                    "tiled AO adjoints require one ordered AO sum"
                                )
                            tile_builder.add(source, identifier, terms[0])
                        if interleave and sums is not None:
                            sums.setdefault(dimensions_by_label[reduced[0]], []).append(
                                (identifier, term)
                            )
                        else:
                            text.append(f"      {identifier} += {term};")
                            text.extend("    }" for _ in reduced)
                        text.append(
                            f"    if (!isfinite({identifier})) atomicExch(status, 1);"
                        )
                        values[source] = identifier
                        return identifier
                    arguments = [
                        elementwise(
                            value,
                            root,
                            values,
                            positions_map,
                            dims_map,
                            pointers,
                            coords,
                            sums,
                            tile_builder,
                        )
                        for value in source.inputs
                    ]
                    if source.op == "constant":
                        literals = source.attrs["values"]
                        if not literals or len(set(literals)) != 1:
                            raise ValueError(
                                "affine CUDA requires a uniform, nonempty witness literal"
                            )
                        value = factor(literals[0])
                    elif source.op == "multiply":
                        value = " * ".join(arguments)
                    else:
                        value = "0.0 + " + " + ".join(
                            f"{factor(coefficient)} * {argument}"
                            for coefficient, argument in zip(
                                source.attrs["coefficients"], arguments, strict=True
                            )
                        )
                    if source is root:
                        return value
                    text.append(f"    const double {identifier} = {value};")
                    text.append(
                        f"    if (!isfinite({identifier})) atomicExch(status, 1);"
                    )
                    values[source] = identifier
                    return identifier

                expression = elementwise(
                    node,
                    node,
                    local_values,
                    positions,
                    node_dims,
                    {
                        source: f"operand_{operand}"
                        for operand, source in enumerate(kernel_inputs[node])
                    },
                    coordinates,
                    ordered_sums,
                    tile,
                )
                epilogue: list[str] = []
                if ordered_sums:
                    epilogue = text[epilogue_begin:]
                    del text[epilogue_begin:]
                    acc_limit = (
                        split_spec.accumulator_limit
                        if split_spec is not None
                        else program_target.effective_accumulator_limit
                    )
                    for extent, sums in ordered_sums.items():
                        # Split interleaved accumulators according to the
                        # register-budget pass instead of holding all terms live.
                        for start in range(0, len(sums), acc_limit):
                            group = sums[start : start + acc_limit]
                            text.extend(
                                f"    double {acc_name} = 0.0;" for acc_name, _ in group
                            )
                            text.append(
                                f"    for (std::size_t inner = 0; inner < {extent}; ++inner) {{"
                            )
                            text.extend(
                                f"      {acc_name} += {acc_term};"
                                for acc_name, acc_term in group
                            )
                            text.append("    }")
                    text.extend(epilogue)
                if tile is not None:
                    if not ordered_sums:
                        raise ValueError("tiled AO adjoint output has no AO reduction")
                    ao_tiles_emitted[node] = tile.emit(
                        [
                            *epilogue,
                            f"  const double value = {expression};",
                            "  task.output[(right + right_lane) * task.output_stride +",
                            "              p * shape.nao + orbital + output_lane] = value;",
                            "  if (!isfinite(value)) atomicExch(status, 1);",
                        ]
                    )
            elif node.op == "transpose":
                input_coordinates = [""] * len(coordinates)
                for axis, source in enumerate(node.attrs["axes"]):
                    input_coordinates[source] = coordinates[axis]
                expression = f"operand_0[{address(input_coordinates, node_dims[node.inputs[0]])}]"
            elif node.op == "broadcast":
                input_coordinates = [coordinates[axis] for axis in node.attrs["axes"]]
                expression = f"operand_0[{address(input_coordinates, node_dims[node.inputs[0]])}]"
            else:
                if node.op == "reduce":
                    labels = (tuple(range(len(node.inputs[0].spec.indices))),)
                    output_labels = tuple(
                        axis for axis in labels[0] if axis not in node.attrs["axes"]
                    )
                else:
                    labels = node.attrs["labels"]
                    output_labels = node.attrs["output"]
                label_dimensions = {}
                for source, source_labels in zip(node.inputs, labels, strict=True):
                    label_dimensions.update(
                        zip(source_labels, node_dims[source], strict=True)
                    )
                label_coordinates = dict(zip(output_labels, coordinates, strict=True))
                reduced = sorted(label_dimensions.keys() - label_coordinates.keys())
                text.append("    double sum = 0.0;")
                for label in reduced:
                    coordinate = f"reduction_{label}"
                    label_coordinates[label] = coordinate
                    text.append(
                        f"    for (std::size_t {coordinate} = 0; {coordinate} < "
                        f"{label_dimensions[label]}; ++{coordinate}) {{"
                    )
                terms = [
                    factor((1, 1) if node.op == "reduce" else node.attrs["coefficient"])
                ]
                for operand, (source, source_labels) in enumerate(
                    zip(node.inputs, labels, strict=True)
                ):
                    terms.append(
                        f"operand_{operand}[{address([label_coordinates[label] for label in source_labels], node_dims[source])}]"
                    )
                text.append("      sum += " + " * ".join(terms) + ";")
                text.extend("    }" for _ in reduced)
                expression = "sum"
            text.extend(
                [
                    f"    const double value = {expression};",
                    "    output[position] = value;",
                    "    if (!isfinite(value)) atomicExch(status, 1);",
                    "  }",
                    "}",
                ]
            )

        if ao_tiles_emitted:
            text.extend(code for code, _ in ao_tiles_emitted.values())
            for group in ao_tile_groups:
                members = group.members
                tile_arity = max(len(kernel_inputs[node]) for node in members)
                tile_sizes = ", ".join(
                    f"ao_tile_storage({matrix_count}, {panel_count})"
                    for _, (matrix_count, panel_count) in (
                        ao_tiles_emitted[node] for node in members
                    )
                )
                task_type = f"AoTileTasks_{name}_{group.group_id}"
                text.append(
                    f"struct {task_type} {{ AoTileTask<{tile_arity}> panels[{len(members)}]; }};\n"
                    f"__global__ void {name}_tiles_{group.group_id}(Extents shape, unsigned rights,\n"
                    f"    const __grid_constant__ {task_type} tasks, int* status) {{\n"
                    "  if (__syncthreads_or(!threadIdx.x && atomicAdd(status, 0))) return;\n"
                    f"  constexpr auto shared_words = std::max({{{tile_sizes}}});\n"
                    f"  static_assert(shared_words * sizeof(double) <= {program_target.max_shared_bytes});\n"
                    "  __shared__ double tile_scratch[shared_words];\n"
                    "  switch (blockIdx.z) {"
                )
                for task_index, node in enumerate(members):
                    text.append(
                        f"    case {task_index}: {name}_tile_{positions[node]}(shape, rights, "
                        f"tasks.panels[{task_index}], tile_scratch, status); break;"
                    )
                text.append("  }\n}")

        # Emit partitioned liveness/cross-size arena layout.
        arena = plan.arena
        if batched:
            text.append(
                f"inline bool layout_{name}(Extents shape, std::size_t* sizes, "
                "std::size_t* offsets, std::size_t& shared_elements, "
                "std::size_t& lane_elements) {\n"
                "  (void)shape; shared_elements = 0; lane_elements = 0;"
            )
            for index, node in enumerate(nodes):
                text.append(
                    f"  if (!extent_product({{{', '.join(node_dims[node])}}}, sizes[{index}])) return false;"
                )
                text.append(f"  offsets[{index}] = 0;")
            for slot in arena.shared_slots:
                caps = ", ".join(f"sizes[{idx}]" for idx in slot.representative_indices)
                slot_var = f"shared_slot_{slot.slot_id}"
                text.append(
                    f"  std::size_t {slot_var} = 0;\n"
                    f"  if (!reserve_slot({{{caps}}}, {slot_var}, shared_elements)) return false;"
                )
                for idx in slot.member_indices:
                    text.append(f"  offsets[{idx}] = {slot_var};")
            for slot in arena.varying_slots:
                caps = ", ".join(f"sizes[{idx}]" for idx in slot.representative_indices)
                slot_var = f"lane_slot_{slot.slot_id}"
                text.append(
                    f"  std::size_t {slot_var} = 0;\n"
                    f"  if (!reserve_slot({{{caps}}}, {slot_var}, lane_elements)) return false;"
                )
                for idx in slot.member_indices:
                    text.append(f"  offsets[{idx}] = shared_elements + {slot_var};")
            text.extend(
                [
                    "  if (lane_elements > std::numeric_limits<std::size_t>::max() / sizeof(double) - shared_elements) return false;",
                    "  return true;",
                    "}",
                    (
                        f"inline cudaError_t workspace_{name}(Extents shape, std::size_t& bytes) {{\n"
                        f"  std::size_t sizes[{len(nodes)}]{{}}, offsets[{len(nodes)}]{{}}, shared_elements{{}}, lane_elements{{}};\n"
                        "  bytes = 0;\n"
                        f"  if (!layout_{name}(shape, sizes, offsets, shared_elements, lane_elements)) return cudaErrorInvalidValue;\n"
                        "  bytes = (shared_elements + lane_elements) * sizeof(double);\n"
                        "  return cudaSuccess;\n}"
                    ),
                    (
                        f"inline cudaError_t workspace_{name}_batch(Extents shape, unsigned lanes, std::size_t& bytes) {{\n"
                        f"  std::size_t sizes[{len(nodes)}]{{}}, offsets[{len(nodes)}]{{}}, shared_elements{{}}, lane_elements{{}};\n"
                        "  bytes = 0;\n"
                        f"  if (!lanes || lanes > 65535 || !layout_{name}(shape, sizes, offsets, shared_elements, lane_elements)) return cudaErrorInvalidValue;\n"
                        "  const auto max_elements = std::numeric_limits<std::size_t>::max() / sizeof(double);\n"
                        "  if (lane_elements && lane_elements > (max_elements - shared_elements) / lanes) return cudaErrorInvalidValue;\n"
                        "  bytes = (shared_elements + std::size_t(lanes) * lane_elements) * sizeof(double);\n"
                        "  return cudaSuccess;\n}"
                    ),
                ]
            )
        else:
            text.append(
                f"inline bool layout_{name}(Extents shape, std::size_t* sizes, "
                "std::size_t* offsets, std::size_t& bytes) {\n"
                "  (void)shape; std::size_t elements = 0;"
            )
            for index, node in enumerate(nodes):
                text.append(
                    f"  if (!extent_product({{{', '.join(node_dims[node])}}}, sizes[{index}])) return false;"
                )
                text.append(f"  offsets[{index}] = 0;")
            for slot in arena.shared_slots:
                caps = ", ".join(f"sizes[{idx}]" for idx in slot.representative_indices)
                slot_var = f"slot_{slot.slot_id}"
                text.append(
                    f"  std::size_t {slot_var} = 0;\n"
                    f"  if (!reserve_slot({{{caps}}}, {slot_var}, elements)) return false;"
                )
                for idx in slot.member_indices:
                    text.append(f"  offsets[{idx}] = {slot_var};")
            text.append("  bytes = elements * sizeof(double);\n  return true;\n}")
            text.append(
                f"inline cudaError_t workspace_{name}(Extents shape, std::size_t& bytes) {{\n"
                f"  std::size_t sizes[{len(nodes)}]{{}}, offsets[{len(nodes)}]{{}};\n"
                "  bytes = 0;\n"
                f"  return layout_{name}(shape, sizes, offsets, bytes) ? cudaSuccess : cudaErrorInvalidValue;\n}}"
            )

        parameters = [f"const double* input_{node.attrs['name']}" for node in inputs]
        parameters += [f"double* output_{output}" for output in program.outputs]
        lane_arg = (
            f", RightBatch<{len(inputs)}, {len(program.outputs)}> lanes = {{}}"
            if batched
            else ""
        )
        if batched:
            text.append(
                f"inline cudaError_t launch_{name}(Extents shape, {', '.join(parameters)}, "
                f"void* workspace, std::size_t workspace_bytes, int* status, cudaStream_t stream{lane_arg}) {{\n"
                f"  std::size_t sizes[{len(nodes)}]{{}}, offsets[{len(nodes)}]{{}}, shared_elements{{}}, lane_elements{{}};\n"
                f"  if (!lanes.count || lanes.count > 65535 || !status || !layout_{name}(shape, sizes, offsets, shared_elements, lane_elements))\n"
                "    return cudaErrorInvalidValue;\n"
                "  const std::size_t shared_bytes = shared_elements * sizeof(double);\n"
                "  const std::size_t lane_bytes = lane_elements * sizeof(double);\n"
                "  if (shared_bytes > workspace_bytes || (lane_bytes && lane_bytes > (workspace_bytes - shared_bytes) / lanes.count))\n"
                "    return cudaErrorInvalidValue;\n"
                "  const std::size_t required_bytes = shared_bytes + std::size_t(lanes.count) * lane_bytes;\n"
                "  if (required_bytes && (!workspace || reinterpret_cast<std::size_t>(workspace) % alignof(double)))\n"
                "    return cudaErrorInvalidValue;\n"
                "  auto* base = static_cast<double*>(workspace);\n"
                "  const std::size_t lane_words = lane_elements;"
            )
        else:
            text.append(
                f"inline cudaError_t launch_{name}(Extents shape, {', '.join(parameters)}, "
                f"void* workspace, std::size_t workspace_bytes, int* status, cudaStream_t stream) {{\n"
                f"  std::size_t sizes[{len(nodes)}]{{}}, offsets[{len(nodes)}]{{}}, bytes{{}};\n"
                f"  if (!layout_{name}(shape, sizes, offsets, bytes) || bytes > workspace_bytes || !status ||\n"
                "      (bytes && (!workspace || reinterpret_cast<std::size_t>(workspace) % alignof(double))))\n"
                "    return cudaErrorInvalidValue;\n  auto* base = static_cast<double*>(workspace);"
            )

        if ao_tiles_emitted:
            text.append(
                "  const bool tiled = lanes.tiled_ao && lanes.count > 1 &&\n"
                "      use_ao_adjoint_tiles(shape) && shape.points &&\n"
                "      ((shape.points - 1) / ao_tile_points + 1) <= 2147483647 / (shape.nao / ao_tile_rows);"
            )
        pointers: dict[Node, str] = {}
        strides: dict[Node, str] = {}
        for i, node in enumerate(inputs):
            index = positions[node]
            pointer = f"input_{node.attrs['name']}"
            pointers[node] = pointer
            strides[node] = f"lanes.input.offsets[{i}]" if node in varying else "0"
            text.append(
                f"  if (sizes[{index}] && !{pointer}) return cudaErrorInvalidValue;"
            )
        for output, node in program.outputs.items():
            text.append(
                f"  if (sizes[{positions[node]}] && !output_{output}) return cudaErrorInvalidValue;"
            )
        text.append("  cudaError_t error = cudaSuccess;")
        scans = []
        for node in inputs:
            if node.attrs["name"] in authenticated:
                continue
            index = positions[node]
            if program_policy.fuse_io:
                count = f"sizes[{index}]"
                if batched and node not in varying:
                    count = f"lanes.shared_ready ? 0 : {count}"
                scans.append(
                    f"{{{pointers[node]}, nullptr, {count}, 0, {strides[node]}, 0}}"
                )
                continue
            text.append(
                f"  if (sizes[{index}]) finite_input<<<blocks(sizes[{index}]), 128, 0, stream>>>"
                f"({pointers[node]}, sizes[{index}], status);\n"
                "  if ((error = cudaGetLastError()) != cudaSuccess) return error;"
            )
        rights = ", lanes.count" if batched else ""
        if scans:
            text.append(
                f"  error = launch_panel_io<false>(IoPanels<{len(scans)}>{{{{"
                + ", ".join(scans)
                + f"}}}}, status, stream{rights});\n"
                "  if (error != cudaSuccess) return error;"
            )
        for index, node in enumerate(nodes):
            if node.op == "input":
                continue
            pointers[node] = f"base + offsets[{index}]"
            strides[node] = "lane_words" if node in varying else "0"
            if node in absorbed:
                continue
            operands = ", ".join(pointers[source] for source in kernel_inputs[node])
            grid = (
                f"static_cast<unsigned>(sizes[{index}] < 65535 ? sizes[{index}] : 65535)"
                if node in cooperative
                else f"blocks(sizes[{index}])"
            )
            threads = cooperative[node].threads if node in cooperative else 128
            lane_offsets = ""
            if batched and node in varying:
                grid = f"dim3({grid}, lanes.count)"
                lane_offsets = (
                    ", {{"
                    + ", ".join(
                        strides[source] for source in (*kernel_inputs[node], node)
                    )
                    + "}}"
                )
            shared_guard = (
                " && !lanes.shared_ready" if batched and node not in needed else ""
            )
            if node in ao_tiles_emitted:
                shared_guard += " && !tiled"
            if node in matrices:
                batch, rows, columns, inner = matrix_extents(
                    node, matrices[node].axes, extents
                )
                mat_grid = (
                    "dim3(static_cast<unsigned>(tiles < 65535 ? tiles : 65535), lanes.count)"
                    if batched and node in varying
                    else "static_cast<unsigned>(tiles < 65535 ? tiles : 65535)"
                )
                text.append(f"""
  if (sizes[{index}]{shared_guard} && use_matrix_tiles({rows}, {columns}, {inner})) {{
    const auto tiles = ({batch}) * matrix_tile_count({rows}) * matrix_tile_count({columns});
    {name}_node_{index}_matrix<<<{mat_grid},
        matrix_tile * matrix_tile, 0, stream>>>(shape, tiles, {rows}, {columns}, {inner},
        {operands}, {pointers[node]}, status{lane_offsets});
    if ((error = cudaGetLastError()) != cudaSuccess) return error;
  }} else""")
            launch = (
                f"{name}_node_{index}<<<{grid}, {threads}, 0, stream>>>"
                f"(shape, sizes[{index}], {operands + ', ' if operands else ''}{pointers[node]}, status{lane_offsets});"
            )
            if shared_guard:
                text.append(
                    f"  if (sizes[{index}]{shared_guard}) {{\n    {launch}\n"
                    "    if ((error = cudaGetLastError()) != cudaSuccess) return error;\n  }"
                )
            else:
                text.append(
                    f"  if (sizes[{index}]) {{\n    {launch}\n"
                    "    if ((error = cudaGetLastError()) != cudaSuccess) return error;\n  }"
                )
        if ao_tiles_emitted:
            text.append(
                "  if (tiled) {\n"
                "    const auto blocks_x = (shape.nao / ao_tile_rows) * ((shape.points - 1) / ao_tile_points + 1);\n"
                "    const auto blocks_y = (lanes.count - 1) / ao_tile_rights + 1;"
            )
            for group in ao_tile_groups:
                members = group.members
                tasks = []
                for node in members:
                    operands = ", ".join(
                        pointers[source] for source in kernel_inputs[node]
                    )
                    offsets = ", ".join(
                        strides[source] for source in kernel_inputs[node]
                    )
                    tasks.append(
                        f"{{{{{operands}}}, {{{{{offsets}}}}}, {pointers[node]}, lane_words}}"
                    )
                text.append(
                    f"    {name}_tiles_{group.group_id}<<<dim3(blocks_x, blocks_y, {len(members)}),\n"
                    f"        ao_tile_threads, 0, stream>>>(shape, lanes.count,\n"
                    f"        AoTileTasks_{name}_{group.group_id}{{{{"
                    + ", ".join(tasks)
                    + "}}, status);\n"
                    "    if ((error = cudaGetLastError()) != cudaSuccess) return error;"
                )
            text.append("  }")
        publications = []
        for i, (output, node) in enumerate(program.outputs.items()):
            index = positions[node]
            if program_policy.fuse_io:
                extent = node_dims[node][0] if output in symmetric else "0"
                count = f"sizes[{index}]"
                stride = f"lanes.output.offsets[{i}]" if node in varying else "0"
                if batched and node not in varying:
                    count = f"lanes.shared_ready ? 0 : {count}"
                publications.append(
                    f"{{{pointers[node]}, output_{output}, {count}, {extent}, {strides[node]}, {stride}}}"
                )
                continue
            kernel = "publish_symmetric" if output in symmetric else "publish"
            extent = f"{node_dims[node][0]}, " if output in symmetric else ""
            text.append(
                f"  if (sizes[{index}]) {kernel}<<<blocks(sizes[{index}]), 128, 0, stream>>>"
                f"({pointers[node]}, output_{output}, sizes[{index}], {extent}status);\n"
                "  if ((error = cudaGetLastError()) != cudaSuccess) return error;"
            )
        if publications:
            text.append(
                f"  return launch_panel_io<true>(IoPanels<{len(publications)}>{{{{"
                + ", ".join(publications)
                + f"}}}}, status, stream{rights});"
            )
        else:
            text.append("  return cudaSuccess;")
        text.append("}")
    text.append(f"}}  // namespace {namespace}\n")
    return "\n".join(text)
