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
from .affine_passes import (
    affine_address as _address,
)
from .affine_passes import (
    affine_product as _product,
)
from .affine_passes import (
    decompose_linear_offset as _decompose_linear_offset,
)
from .affine_passes import (
    format_scaled_term as _format_scaled_term,
)
from .affine_passes import (
    sum_weighted_terms as _sum_weighted_terms,
)
from .transpose_lowering import coalesce_symbolic_transpose

if typing.TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from .ir import Node
    from .program import Program


_TILE = 16
# Retain internal aliases for existing compiler/test callers.
_matrix_axes = matrix_axes
_matrix_extents = matrix_extents


def _factor(pair: tuple[int, int]) -> str:
    """Emit an exact rational FP64 factor ``(num.0 / den.0)``."""
    value = Fraction(*pair)
    return f"({value.numerator}.0 / {value.denominator}.0)"


def _is_unit_factor(pair: tuple[int, int]) -> bool:
    """Return True when a rational coefficient equals 1 exactly."""
    return Fraction(*pair) == 1


def _scale_product(pair: tuple[int, int], operands: Sequence[str]) -> str:
    """Emit ``coeff * op0 * ...``, eliding exact unit ``(1.0 / 1.0) *`` multipliers."""
    if not operands:
        return _factor(pair)
    if _is_unit_factor(pair):
        return " * ".join(operands)
    return " * ".join((_factor(pair), *operands))


def _emit_failed_guard(indent: str = "  ") -> list[str]:
    """Emit a block-shared status check on GPU with a host-shim fallback.

    Checking ``status`` once per thread block cuts global atomic traffic by
    128x on CUDA devices while preserving single-thread host-shim compilation
    (where ``__CUDA_ARCH__`` is undefined and ``__shared__``/``__syncthreads``
    are absent).
    """
    return [
        "#ifdef __CUDA_ARCH__",
        f"{indent}__shared__ int failed;",
        f"{indent}if (!threadIdx.x) failed = atomicAdd(status, 0);",
        f"{indent}__syncthreads();",
        f"{indent}if (failed) return;",
        "#else",
        f"{indent}if (atomicAdd(status, 0)) return;",
        "#endif",
    ]


def _emit_incremental_coords(
    dimensions: Sequence[str],
    coord_names: Sequence[str],
    indent: str,
    *,
    maybe_unused: bool = True,
) -> list[str]:
    """Decode row-major coordinates from ``position`` with ``rank - 1`` divisions.

    For rank-1 tensors ``coordinate_0 = position`` requires zero divisions; for
    higher ranks, quotient-remainder peeling computes each axis via
    ``rem - q * dim`` without modulo instructions and skips the redundant outer
    modulo (valid because ``position < prod(dimensions)``).
    """
    rank = len(dimensions)
    if rank == 0:
        return []
    attr = "[[maybe_unused]] " if maybe_unused else ""
    if rank == 1:
        return [f"{indent}{attr}const std::size_t {coord_names[0]} = position;"]
    lines = [f"{indent}std::size_t coord_rem = position;"]
    for axis in range(rank - 1, 0, -1):
        quot = f"coord_q_{axis}"
        lines.append(
            f"{indent}const std::size_t {quot} = coord_rem / {dimensions[axis]};"
        )
        lines.append(
            f"{indent}{attr}const std::size_t {coord_names[axis]} = "
            f"coord_rem - {quot} * {dimensions[axis]};"
        )
        lines.append(f"{indent}coord_rem = {quot};")
    lines.append(f"{indent}{attr}const std::size_t {coord_names[0]} = coord_rem;")
    return lines


def _has_indexed_absorbed_child(root: Node, absorbed: frozenset[Node]) -> bool:
    """Return True if an elementwise root absorbs any node needing coordinates."""
    stack = list(root.inputs)
    seen: set[Node] = set()
    while stack:
        current = stack.pop()
        if current in seen or current not in absorbed:
            continue
        seen.add(current)
        if current.op in ("einsum", "reduce", "transpose", "broadcast"):
            return True
        stack.extend(current.inputs)
    return False


_OperandAccess = tuple[str, tuple[str, ...], tuple[str, ...]]


def _emit_reduction_loop_nest(
    *,
    indent: str,
    loop_vars: tuple[str, ...],
    loop_extents: tuple[str, ...],
    accumulators: Sequence[tuple[str, tuple[int, int], tuple[_OperandAccess, ...]]],
    prefix: str,
    declare_accumulators: bool = True,
) -> list[str]:
    """Emit a hoisted, load-CSE'd reduction loop nest of depth ``len(loop_vars) >= 1``.

    Preserves exact ascending reduction order and bit-exact IEEE-754 arithmetic
    for every accumulator while:
    1. Hoisting loop-invariant operand loads to the outermost valid loop level.
    2. Deduplicating identical operand loads shared across interleaved
       accumulators (e.g., density matrix reads in multi-term grid contractions).
    3. Hoisting linear base offsets and compound strides outside the inner loop.
    """
    depth = len(loop_vars)
    loop_index = {var: idx for idx, var in enumerate(loop_vars)}
    counts: dict[_OperandAccess, int] = {}
    ordered_keys: list[_OperandAccess] = []
    for _, _, operands in accumulators:
        for key in operands:
            if key not in counts:
                counts[key] = 0
                ordered_keys.append(key)
            counts[key] += 1

    base_decls: list[list[str]] = [[] for _ in range(depth + 1)]
    load_decls: list[list[str]] = [[] for _ in range(depth + 1)]
    base_cache: dict[tuple[int, str], str] = {}
    stride_cache: dict[str, str] = {}
    operand_exprs: dict[_OperandAccess, str] = {}
    base_counter = 0
    stride_counter = 0
    load_counter = 0

    def get_base_ref(level: int, terms: tuple[tuple[str, str], ...]) -> str:
        nonlocal base_counter
        if len(terms) == 1 and terms[0][1] == "1":
            return terms[0][0]
        expr = _sum_weighted_terms(terms)
        cache_key = (level, expr)
        if cache_key not in base_cache:
            var_name = f"{prefix}_base_{base_counter}"
            base_counter += 1
            base_cache[cache_key] = var_name
            base_decls[level].append(f"const std::size_t {var_name} = {expr};")
        return base_cache[cache_key]

    def get_stride_ref(strides: tuple[str, ...]) -> str:
        nonlocal stride_counter
        expr = " + ".join(strides)
        if expr == "1" or (len(strides) == 1 and " " not in expr):
            return expr
        if expr not in stride_cache:
            var_name = f"{prefix}_stride_{stride_counter}"
            stride_counter += 1
            stride_cache[expr] = var_name
            base_decls[0].append(f"const std::size_t {var_name} = {expr};")
        return stride_cache[expr]

    for key in ordered_keys:
        ptr, coord_exprs, dim_exprs = key
        level = max(
            (loop_index[c] + 1 for c in coord_exprs if c in loop_index), default=0
        )
        if level == 0:
            index_expr = _address(coord_exprs, dim_exprs)
        else:
            active_var = loop_vars[level - 1]
            base_terms, var_strides = _decompose_linear_offset(
                coord_exprs, dim_exprs, active_var
            )
            stride_ref = get_stride_ref(var_strides)
            step_expr = (
                active_var if stride_ref == "1" else f"{active_var} * {stride_ref}"
            )
            if base_terms:
                base_level = max(
                    (loop_index[c] + 1 for c, _ in base_terms if c in loop_index),
                    default=0,
                )
                base_ref = get_base_ref(base_level, base_terms)
                index_expr = f"{base_ref} + {step_expr}"
            else:
                index_expr = step_expr
        raw_load = f"{ptr}[{index_expr}]"
        if level < depth or counts[key] >= 2:
            load_var = f"{prefix}_load_{load_counter}"
            load_counter += 1
            load_decls[level].append(f"const double {load_var} = {raw_load};")
            operand_exprs[key] = load_var
        else:
            operand_exprs[key] = raw_load

    lines: list[str] = []
    if declare_accumulators:
        for acc_name, _, _ in accumulators:
            lines.append(f"{indent}double {acc_name} = 0.0;")
    for decl in base_decls[0]:
        lines.append(f"{indent}{decl}")
    for decl in load_decls[0]:
        lines.append(f"{indent}{decl}")
    for d in range(depth):
        cur_indent = indent + "  " * d
        lines.append(
            f"{cur_indent}for (std::size_t {loop_vars[d]} = 0; "
            f"{loop_vars[d]} < {loop_extents[d]}; ++{loop_vars[d]}) {{"
        )
        body_indent = cur_indent + "  "
        for decl in base_decls[d + 1]:
            lines.append(f"{body_indent}{decl}")
        for decl in load_decls[d + 1]:
            lines.append(f"{body_indent}{decl}")
    inner_indent = indent + "  " * depth
    for acc_name, coeff_pair, operands in accumulators:
        rhs = _scale_product(coeff_pair, [operand_exprs[key] for key in operands])
        lines.append(f"{inner_indent}{acc_name} += {rhs};")
    for d in range(depth - 1, -1, -1):
        lines.append(f"{indent + '  ' * d}}}")
    return lines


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
#ifdef __CUDA_ARCH__
  __shared__ int failed;
  if (!threadIdx.x) failed = atomicAdd(status, 0);
  __syncthreads();
  if (failed) return;
#else
  if (atomicAdd(status, 0)) return;
#endif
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
#ifdef __CUDA_ARCH__
  __shared__ int failed;
  if (!threadIdx.x) failed = atomicAdd(status, 0);
  __syncthreads();
  if (failed) return;
#else
  if (atomicAdd(status, 0)) return;
#endif
  for (std::size_t position = blockIdx.x * blockDim.x + threadIdx.x; position < size;
       position += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
    const auto row = position / extent;
    const auto column = position - row * extent;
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
  if constexpr (Publish) {
#ifdef __CUDA_ARCH__
    __shared__ int failed;
    if (!threadIdx.x) failed = atomicAdd(status, 0);
    __syncthreads();
    if (failed) return;
#else
    if (atomicAdd(status, 0)) return;
#endif
  }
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
      std::size_t source = i;
      if (const auto n = panel.square_extent) {
        const auto row = i / n;
        const auto column = i - row * n;
        if (row > column) source = column * n + row;
      }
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
        axes: tuple[tuple[int, ...], ...],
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
        group_of_label = {
            label: g_idx for g_idx, group in enumerate(axes) for label in group
        }
        group_coord_names = {0: "batch", 1: "row", 2: "column"}

        def plan_operand(
            operand_labels: tuple[int, ...],
            inner_coord_name: str,
            inner_prefix: str,
        ) -> tuple[
            list[tuple[str, str]],
            list[tuple[str, str]],
            set[int],
        ]:
            """Decompose operand offsets into K-invariant base terms and K-varying terms.

            Contiguous occurrences of any flattened axis group (batch, row, column,
            or inner) emit direct ``coord * tail_stride`` terms with zero integer
            divisions or modulos.
            """
            base_terms: list[tuple[str, str]] = []
            inner_terms: list[tuple[str, str]] = []
            decoded_groups: set[int] = set()
            pos = 0
            n_labels = len(operand_labels)
            while pos < n_labels:
                matched = False
                for g_idx, group in enumerate(axes):
                    m = len(group)
                    if m and operand_labels[pos : pos + m] == group:
                        tail_stride = _product(
                            [extents_by_label[lbl] for lbl in operand_labels[pos + m :]]
                        )
                        coord_var = (
                            inner_coord_name if g_idx == 3 else group_coord_names[g_idx]
                        )
                        (inner_terms if g_idx == 3 else base_terms).append(
                            (coord_var, tail_stride)
                        )
                        pos += m
                        matched = True
                        break
                if matched:
                    continue
                lbl = operand_labels[pos]
                g_idx = group_of_label[lbl]
                decoded_groups.add(g_idx)
                tail_stride = _product(
                    [extents_by_label[tail] for tail in operand_labels[pos + 1 :]]
                )
                coord_var = f"{inner_prefix}_c_{lbl}" if g_idx == 3 else f"m_c_{lbl}"
                (inner_terms if g_idx == 3 else base_terms).append(
                    (coord_var, tail_stride)
                )
                pos += 1
            return base_terms, inner_terms, decoded_groups

        def emit_group_decode(
            group: tuple[int, ...],
            flat_var: str,
            name_prefix: str,
            temp_tag: str,
            indent: str,
            *,
            declare: bool = True,
        ) -> list[str]:
            """Decode a non-contiguous flattened group with ``len(group) - 1`` divisions."""
            decl = "const std::size_t " if declare else ""
            if len(group) == 1:
                return [f"{indent}{decl}{name_prefix}_{group[0]} = {flat_var};"]
            rem_var = f"{temp_tag}_rem"
            lines = [f"{indent}std::size_t {rem_var} = {flat_var};"]
            for axis in range(len(group) - 1, 0, -1):
                lbl = group[axis]
                dim = extents_by_label[lbl]
                q_var = f"{temp_tag}_q_{axis}"
                lines.append(f"{indent}const std::size_t {q_var} = {rem_var} / {dim};")
                lines.append(
                    f"{indent}{decl}{name_prefix}_{lbl} = {rem_var} - {q_var} * {dim};"
                )
                lines.append(f"{indent}{rem_var} = {q_var};")
            lines.append(f"{indent}{decl}{name_prefix}_{group[0]} = {rem_var};")
            return lines

        lhs_base_terms, lhs_inner_terms, lhs_dec = plan_operand(
            labels[lhs], "column_inner", "lhs_in"
        )
        rhs_base_terms, rhs_inner_terms, rhs_dec = plan_operand(
            labels[rhs], "row_inner", "rhs_in"
        )
        out_base_terms, _, out_dec = plan_operand(node.attrs["output"], "0", "out_in")

        has_batch = bool(axes[0])
        batch_decode = 0 in (lhs_dec | rhs_dec | out_dec)
        row_decode = 1 in (lhs_dec | out_dec)
        col_decode = 2 in (rhs_dec | out_dec)
        lhs_inner_decode = 3 in lhs_dec
        rhs_inner_decode = 3 in rhs_dec

        hoisted_strides: list[str] = []
        stride_vars: dict[str, str] = {}

        def bind_stride(stride: str, hint: str) -> str:
            if stride == "1" or " " not in stride:
                return stride
            if stride not in stride_vars:
                var_name = f"{hint}_stride_{len(stride_vars)}"
                stride_vars[stride] = var_name
                hoisted_strides.append(f"  const std::size_t {var_name} = {stride};")
            return stride_vars[stride]

        def bind_terms(
            terms: list[tuple[str, str]], hint: str
        ) -> list[tuple[str, str]]:
            return [(coord, bind_stride(stride, hint)) for coord, stride in terms]

        lhs_base_terms = bind_terms(lhs_base_terms, "lhs")
        lhs_inner_terms = bind_terms(lhs_inner_terms, "lhs_in")
        rhs_base_terms = bind_terms(rhs_base_terms, "rhs")
        rhs_inner_terms = bind_terms(rhs_inner_terms, "rhs_in")
        out_base_terms = bind_terms(out_base_terms, "out")

        scalar_decls = [
            f"  const double scalar_{index} = operand_{index}[0];"
            for index in range(len(labels))
            if index not in (lhs, rhs)
        ]
        term = _scale_product(
            node.attrs["coefficient"],
            [
                "lhs_tile[lane_row][inner_lane]"
                if index == lhs
                else "rhs_tile[inner_lane][lane_column]"
                if index == rhs
                else f"scalar_{index}"
                for index in range(len(labels))
            ],
        )

        body: list[str] = [
            f"__global__ void {symbol}_matrix(Extents shape, std::size_t tiles, std::size_t rows,",
            f"    std::size_t columns, std::size_t inner{parameters}, double* output, int* status{lane_parameters}) {{",
            "  __shared__ double lhs_tile[matrix_tile][matrix_tile + 1];",
            "  __shared__ double rhs_tile[matrix_tile][matrix_tile + 1];",
            "  __shared__ int failed;",
            "  if (!threadIdx.x) failed = atomicAdd(status, 0);",
            "  __syncthreads();",
            "  if (failed) return;",
        ]
        if lane_binding:
            body.extend(lane_binding.splitlines())
        body.extend(scalar_decls)
        body.extend(hoisted_strides)
        body.extend(
            [
                "  const auto lane_row = threadIdx.x / matrix_tile, lane_column = threadIdx.x % matrix_tile;",
                "  const auto column_tiles = matrix_tile_count(columns);",
                *(
                    ["  const auto row_tiles = matrix_tile_count(rows);"]
                    if has_batch
                    else []
                ),
                "  for (std::size_t tile = blockIdx.x; tile < tiles; tile += gridDim.x) {",
            ]
        )
        if has_batch:
            body.extend(
                [
                    "    const auto tile_rem = tile / column_tiles;",
                    "    const auto tile_col = tile - tile_rem * column_tiles;",
                    "    const auto batch = tile_rem / row_tiles;",
                    "    const auto tile_row = tile_rem - batch * row_tiles;",
                ]
            )
            if batch_decode:
                body.extend(emit_group_decode(axes[0], "batch", "m_c", "batch", "    "))
        else:
            body.extend(
                [
                    "    const auto tile_row = tile / column_tiles;",
                    "    const auto tile_col = tile - tile_row * column_tiles;",
                ]
            )
        body.extend(
            [
                "    const auto row = tile_row * matrix_tile + lane_row;",
                "    const auto column = tile_col * matrix_tile + lane_column;",
                "    const bool valid_row = row < rows;",
                "    const bool valid_column = column < columns;",
            ]
        )
        lhs_transpose_load = (
            not row_decode
            and not lhs_inner_decode
            and ("row", "1") in lhs_base_terms
            and len(lhs_inner_terms) == 1
            and lhs_inner_terms[0][1] != "1"
        )
        rhs_transpose_load = (
            not col_decode
            and not rhs_inner_decode
            and ("column", "1") not in rhs_base_terms
            and len(rhs_inner_terms) == 1
            and rhs_inner_terms[0][1] == "1"
        )

        if row_decode:
            body.extend(f"    std::size_t m_c_{lbl} = 0;" for lbl in axes[1])
            body.append("    std::size_t lhs_base = 0;")
            body.append("    if (valid_row) {")
            body.extend(
                emit_group_decode(axes[1], "row", "m_c", "row", "      ", declare=False)
            )
            body.append(f"      lhs_base = {_sum_weighted_terms(lhs_base_terms)};")
            body.append("    }")
        elif lhs_transpose_load:
            # Row is the stride-1 axis in LHS (A^T * B): swap lane_row/lane_column
            # during the shared-memory load so consecutive threads coalesce reads.
            lhs_load_terms = [
                ("lhs_load_row" if c == "row" else c, s) for c, s in lhs_base_terms
            ]
            body.extend(
                [
                    "    const auto lhs_load_row = tile_row * matrix_tile + lane_column;",
                    "    const bool valid_lhs_load_row = lhs_load_row < rows;",
                    f"    const std::size_t lhs_load_base = valid_lhs_load_row ? ({_sum_weighted_terms(lhs_load_terms)}) : 0;",
                ]
            )
        else:
            lhs_base_expr = _sum_weighted_terms(lhs_base_terms)
            body.append(
                f"    const std::size_t lhs_base = valid_row ? ({lhs_base_expr}) : 0;"
            )
        if col_decode:
            body.extend(f"    std::size_t m_c_{lbl} = 0;" for lbl in axes[2])
            body.append("    std::size_t rhs_base = 0;")
            body.append("    if (valid_column) {")
            body.extend(
                emit_group_decode(
                    axes[2], "column", "m_c", "col", "      ", declare=False
                )
            )
            body.append(f"      rhs_base = {_sum_weighted_terms(rhs_base_terms)};")
            body.append("    }")
        elif rhs_transpose_load:
            # Inner is the stride-1 axis in RHS (A * B^T): swap lane_row/lane_column
            # during the shared-memory load so consecutive threads coalesce reads.
            rhs_load_terms = [
                ("rhs_load_column" if c == "column" else c, s)
                for c, s in rhs_base_terms
            ]
            body.extend(
                [
                    "    const auto rhs_load_column = tile_col * matrix_tile + lane_row;",
                    "    const bool valid_rhs_load_column = rhs_load_column < columns;",
                    f"    const std::size_t rhs_load_base = valid_rhs_load_column ? ({_sum_weighted_terms(rhs_load_terms)}) : 0;",
                ]
            )
        else:
            rhs_base_expr = _sum_weighted_terms(rhs_base_terms)
            body.append(
                f"    const std::size_t rhs_base = valid_column ? ({rhs_base_expr}) : 0;"
            )

        needs_row_inner = lhs_transpose_load or not rhs_transpose_load
        needs_col_inner = (not lhs_transpose_load) or rhs_transpose_load
        inner_decls: list[str] = []
        if needs_row_inner:
            inner_decls.append("      const auto row_inner = begin + lane_row;")
        if needs_col_inner:
            inner_decls.append("      const auto column_inner = begin + lane_column;")

        body.extend(
            [
                "    double sum = 0.0;",
                "    for (std::size_t begin = 0; begin < inner; begin += matrix_tile) {",
                *inner_decls,
            ]
        )
        if lhs_inner_decode:
            body.append("      if (valid_row && column_inner < inner) {")
            body.extend(
                emit_group_decode(
                    axes[3], "column_inner", "lhs_in_c", "lhs_in", "        "
                )
            )
            lhs_inner_expr = _sum_weighted_terms(lhs_inner_terms)
            body.append(
                f"        lhs_tile[lane_row][lane_column] = operand_{lhs}[lhs_base + {lhs_inner_expr}];"
            )
            body.append("      } else {")
            body.append("        lhs_tile[lane_row][lane_column] = 0.0;")
            body.append("      }")
        elif lhs_transpose_load:
            lhs_stride = lhs_inner_terms[0][1]
            body.append(
                "      lhs_tile[lane_column][lane_row] = valid_lhs_load_row && row_inner < inner\n"
                f"          ? operand_{lhs}[lhs_load_base + {_format_scaled_term('row_inner', lhs_stride)}] : 0.0;"
            )
        else:
            lhs_inner_expr = _sum_weighted_terms(lhs_inner_terms)
            body.append(
                "      lhs_tile[lane_row][lane_column] = valid_row && column_inner < inner\n"
                f"          ? operand_{lhs}[lhs_base + {lhs_inner_expr}] : 0.0;"
            )
        if rhs_inner_decode:
            body.append("      if (row_inner < inner && valid_column) {")
            body.extend(
                emit_group_decode(
                    axes[3], "row_inner", "rhs_in_c", "rhs_in", "        "
                )
            )
            rhs_inner_expr = _sum_weighted_terms(rhs_inner_terms)
            body.append(
                f"        rhs_tile[lane_row][lane_column] = operand_{rhs}[rhs_base + {rhs_inner_expr}];"
            )
            body.append("      } else {")
            body.append("        rhs_tile[lane_row][lane_column] = 0.0;")
            body.append("      }")
        elif rhs_transpose_load:
            body.append(
                "      rhs_tile[lane_column][lane_row] = column_inner < inner && valid_rhs_load_column\n"
                f"          ? operand_{rhs}[rhs_load_base + column_inner] : 0.0;"
            )
        else:
            rhs_inner_expr = _sum_weighted_terms(rhs_inner_terms)
            body.append(
                "      rhs_tile[lane_row][lane_column] = row_inner < inner && valid_column\n"
                f"          ? operand_{rhs}[rhs_base + {rhs_inner_expr}] : 0.0;"
            )
        body.extend(
            [
                "      __syncthreads();",
                "      if (begin + matrix_tile <= inner) {",
                "#ifdef __CUDA_ARCH__",
                "        #pragma unroll",
                "#endif",
                "        for (unsigned inner_lane = 0; inner_lane < matrix_tile; ++inner_lane)",
                f"          sum += {term};",
                "      } else {",
                "        const auto valid = inner - begin;",
                "        for (unsigned inner_lane = 0; inner_lane < valid; ++inner_lane)",
                f"          sum += {term};",
                "      }",
                "      __syncthreads();",
                "    }",
                "    if (valid_row && valid_column) {",
                f"      output[{_sum_weighted_terms(out_base_terms)}] = sum;",
                "      if (!isfinite(sum)) atomicExch(status, 1);",
                "    }",
                "  }",
                "}",
            ]
        )
        text.append("\n" + "\n".join(body) + "\n")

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
        tiled_transposes: dict[Node, tuple[str, str, str, list[str], list[int]]] = {}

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

            if node.op == "transpose" and len(node_dims[node]) >= 2:
                c_dims, c_axes = coalesce_symbolic_transpose(
                    node_dims[node],
                    tuple(node.attrs["axes"]),
                    combine=lambda run: _product(run),
                )
                c_rank = len(c_axes)
                if c_rank >= 2 and c_axes[-1] != c_rank - 1:
                    out_of_src_last = c_axes.index(c_rank - 1)
                    src_of_out_last = c_axes[-1]
                    n_in_expr = c_dims[out_of_src_last]
                    n_out_expr = c_dims[-1]
                    other_axes = [
                        ax for ax in range(c_rank - 1) if ax != out_of_src_last
                    ]
                    other_dims = [c_dims[ax] for ax in other_axes]
                    outer_expr = _product(other_dims)
                    tiled_transposes[node] = (
                        outer_expr,
                        n_in_expr,
                        n_out_expr,
                        c_dims,
                        c_axes,
                    )
                    src_group_dims = [""] * c_rank
                    for out_ax, src_ax in enumerate(c_axes):
                        src_group_dims[src_ax] = f"cg_{out_ax}"
                    src_stride_out = _product(src_group_dims[src_of_out_last + 1 :])
                    dst_stride_in = _product(
                        [f"cg_{g}" for g in range(out_of_src_last + 1, c_rank)]
                    )
                    tr_lines = [
                        "#ifdef __CUDACC__",
                        f"__global__ void {name}_node_{index}_transpose(Extents shape, std::size_t total_tiles{parameters}, double* output, int* status{lane_parameters}) {{",
                        "  (void)shape;",
                        "  __shared__ int failed;",
                        "  __shared__ double tile_buf[32][33];",
                        "  if (!threadIdx.x) failed = atomicAdd(status, 0);",
                        "  __syncthreads(); if (failed) return;",
                        *(lane_binding.splitlines() if lane_binding else ()),
                        *(
                            f"  [[maybe_unused]] const std::size_t cg_{g} = {c_dims[g]};"
                            for g in range(c_rank)
                        ),
                        f"  const std::size_t n_in = cg_{out_of_src_last};",
                        f"  const std::size_t n_out = cg_{c_rank - 1};",
                        f"  const std::size_t src_stride_out = {src_stride_out};",
                        f"  const std::size_t dst_stride_in = {dst_stride_in};",
                        "  const std::size_t ti_tiles = (n_in + 31) / 32;",
                        "  const std::size_t tj_tiles = (n_out + 31) / 32;",
                        "  const std::size_t tiles_per_outer = ti_tiles * tj_tiles;",
                        "  const unsigned int lx = threadIdx.x & 31u;",
                        "  const unsigned int ly = threadIdx.x >> 5;",
                        "  for (std::size_t tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {",
                        "    const std::size_t outer_idx = tile / tiles_per_outer;",
                        "    const std::size_t mn_tile = tile - outer_idx * tiles_per_outer;",
                        "    const std::size_t ti = mn_tile / tj_tiles;",
                        "    const std::size_t tj = mn_tile - ti * tj_tiles;",
                    ]
                    if not other_axes:
                        tr_lines.append("    (void)outer_idx;")
                        tr_lines.append("    const std::size_t src_base = 0;")
                        tr_lines.append("    const std::size_t dst_base = 0;")
                    else:
                        tr_lines.append("    std::size_t orem = outer_idx;")
                        src_b_terms: list[tuple[str, str]] = []
                        dst_b_terms: list[tuple[str, str]] = []
                        for pos in reversed(range(len(other_axes))):
                            ax = other_axes[pos]
                            if pos == 0:
                                tr_lines.append(
                                    f"    const std::size_t oc_{pos} = orem;"
                                )
                            else:
                                tr_lines.append(
                                    f"    const std::size_t oq_{pos} = orem / cg_{ax};"
                                )
                                tr_lines.append(
                                    f"    const std::size_t oc_{pos} = orem - oq_{pos} * cg_{ax};"
                                )
                                tr_lines.append(f"    orem = oq_{pos};")
                            src_b_terms.append(
                                (
                                    f"oc_{pos}",
                                    _product(src_group_dims[c_axes[ax] + 1 :]),
                                )
                            )
                            dst_b_terms.append(
                                (
                                    f"oc_{pos}",
                                    _product(
                                        [f"cg_{g}" for g in range(ax + 1, c_rank)]
                                    ),
                                )
                            )
                        tr_lines.append(
                            f"    const std::size_t src_base = {_sum_weighted_terms(src_b_terms)};"
                        )
                        tr_lines.append(
                            f"    const std::size_t dst_base = {_sum_weighted_terms(dst_b_terms)};"
                        )
                    tr_lines.extend(
                        [
                            "    const std::size_t src_i = ti * 32 + lx;",
                            "    const std::size_t src_j0 = tj * 32 + ly;",
                            "    if (src_i < n_in) {",
                            "#pragma unroll",
                            "      for (int row = 0; row < 32; row += 8) {",
                            "        const std::size_t src_j = src_j0 + static_cast<std::size_t>(row);",
                            "        if (src_j < n_out) {",
                            "          const double v = operand_0[src_base + src_j * src_stride_out + src_i];",
                            "          if (!isfinite(v)) atomicExch(status, 1);",
                            "          tile_buf[ly + static_cast<unsigned int>(row)][lx] = v;",
                            "        }",
                            "      }",
                            "    }",
                            "    __syncthreads();",
                            "    const std::size_t dst_i0 = ti * 32 + ly;",
                            "    const std::size_t dst_j = tj * 32 + lx;",
                            "    if (dst_j < n_out) {",
                            "#pragma unroll",
                            "      for (int row = 0; row < 32; row += 8) {",
                            "        const std::size_t dst_i = dst_i0 + static_cast<std::size_t>(row);",
                            "        if (dst_i < n_in) {",
                            "          output[dst_base + dst_i * dst_stride_in + dst_j] = tile_buf[lx][ly + static_cast<unsigned int>(row)];",
                            "        }",
                            "      }",
                            "    }",
                            "    __syncthreads();",
                            "  }",
                            "}",
                            "#endif",
                        ]
                    )
                    text.extend(tr_lines)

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
                text.extend(_emit_incremental_coords(dimensions, coordinates, " "))
                label_coordinates = dict(
                    zip(spec.output_labels, coordinates, strict=True)
                )
                label_coordinates[spec.reduced_label] = "radial"
                # Hoist radial-invariant operand loads, base offsets, and radial
                # strides outside the thread-strided reduction loop.
                coop_exprs: list[str] = []
                for operand, (source, source_labels) in enumerate(
                    zip(node.inputs, spec.labels, strict=True)
                ):
                    coord_tuple = tuple(label_coordinates[lbl] for lbl in source_labels)
                    dim_tuple = node_dims[source]
                    if "radial" not in coord_tuple:
                        text.append(
                            f" const double inv_{operand} = operand_{operand}[{_address(coord_tuple, dim_tuple)}];"
                        )
                        coop_exprs.append(f"inv_{operand}")
                    else:
                        base_terms, radial_strides = _decompose_linear_offset(
                            coord_tuple, dim_tuple, "radial"
                        )
                        stride_expr = " + ".join(radial_strides)
                        if stride_expr == "1":
                            step_expr = "radial"
                        elif len(radial_strides) == 1 and " " not in stride_expr:
                            step_expr = f"radial * {stride_expr}"
                        else:
                            text.append(
                                f" const std::size_t stride_{operand} = {stride_expr};"
                            )
                            step_expr = f"radial * stride_{operand}"
                        if base_terms:
                            if len(base_terms) == 1 and base_terms[0][1] == "1":
                                base_ref = base_terms[0][0]
                            else:
                                text.append(
                                    f" const std::size_t base_{operand} = {_sum_weighted_terms(base_terms)};"
                                )
                                base_ref = f"base_{operand}"
                            coop_exprs.append(
                                f"operand_{operand}[{base_ref} + {step_expr}]"
                            )
                        else:
                            coop_exprs.append(f"operand_{operand}[{step_expr}]")
                coeff_pair = (
                    (1, 1) if node.op == "reduce" else node.attrs["coefficient"]
                )
                term = _scale_product(coeff_pair, coop_exprs)
                text.extend(
                    [
                        " double sum = 0.0;",
                        f" for (std::size_t radial = threadIdx.x; radial < {extent}; radial += {coop_threads}) {{",
                        f"  sum += {term};",
                        " }",
                        " if (!isfinite(sum)) atomicExch(status, 1);",
                        " partials[threadIdx.x] = sum; __syncthreads();",
                    ]
                )
                if coop_threads >= 64:
                    # Tree-reduce down to one warp in shared memory, then finish
                    # the last 32 lanes via bit-exact warp shuffle (eliminating 5
                    # block barriers per output element).
                    text.extend(
                        [
                            "#ifdef __CUDA_ARCH__",
                            f" for (unsigned stride = {coop_threads // 2}; stride >= 32; stride /= 2) {{",
                            "  if (threadIdx.x < stride) partials[threadIdx.x] += partials[threadIdx.x + stride];",
                            "  __syncthreads();",
                            " }",
                            " if (threadIdx.x < 32) {",
                            "  double lane_sum = partials[threadIdx.x];",
                            "  lane_sum += __shfl_down_sync(0xffffffffu, lane_sum, 16);",
                            "  lane_sum += __shfl_down_sync(0xffffffffu, lane_sum, 8);",
                            "  lane_sum += __shfl_down_sync(0xffffffffu, lane_sum, 4);",
                            "  lane_sum += __shfl_down_sync(0xffffffffu, lane_sum, 2);",
                            "  lane_sum += __shfl_down_sync(0xffffffffu, lane_sum, 1);",
                            "  if (!threadIdx.x) { output[position] = lane_sum; if (!isfinite(lane_sum)) atomicExch(status, 1); }",
                            " }",
                            "#else",
                            f" for (unsigned stride = {coop_threads // 2}; stride; stride /= 2) {{",
                            "  if (threadIdx.x < stride) partials[threadIdx.x] += partials[threadIdx.x + stride];",
                            "  __syncthreads();",
                            " }",
                            " if (!threadIdx.x) { output[position] = partials[0]; if (!isfinite(partials[0])) atomicExch(status, 1); }",
                            "#endif",
                        ]
                    )
                else:
                    text.extend(
                        [
                            f" for (unsigned stride = {coop_threads // 2}; stride; stride /= 2) {{",
                            "  if (threadIdx.x < stride) partials[threadIdx.x] += partials[threadIdx.x + stride];",
                            "  __syncthreads();",
                            " }",
                            " if (!threadIdx.x) { output[position] = partials[0]; if (!isfinite(partials[0])) atomicExch(status, 1); }",
                        ]
                    )
                text.extend(
                    [
                        " if (position + gridDim.x < size) __syncthreads(); }",
                        "}",
                    ]
                )
                continue

            text.append(
                f"__global__ void {name}_node_{index}(Extents shape, std::size_t size"
                f"{parameters}, double* output, int* status{lane_parameters}) {{"
            )
            text.extend(_emit_failed_guard("  "))
            if lane_binding:
                text.extend(lane_binding.splitlines())
            text.append(
                "  for (std::size_t position = blockIdx.x * blockDim.x + threadIdx.x; position < size;\n"
                "       position += static_cast<std::size_t>(blockDim.x) * gridDim.x) {"
            )
            dimensions = node_dims[node]
            coordinates = [f"coordinate_{axis}" for axis in range(len(dimensions))]
            # Specialize scalar, leading-contiguous, and trailing-contiguous
            # broadcasts plus coalesced transposes to eliminate redundant
            # 64-bit coordinate divisions inside the grid-stride loop.
            if node.op == "broadcast":
                b_axes = tuple(node.attrs["axes"])
                rank = len(dimensions)
                if not b_axes:
                    text.pop()  # replace grid-stride header after hoisting scalar load
                    text.extend(
                        [
                            "  const double bval = operand_0[0];",
                            "  if (!isfinite(bval)) atomicExch(status, 1);",
                            "  for (std::size_t position = blockIdx.x * blockDim.x + threadIdx.x; position < size;",
                            "       position += static_cast<std::size_t>(blockDim.x) * gridDim.x) {",
                            "    output[position] = bval;",
                            "  }",
                            "}",
                        ]
                    )
                    continue
                if b_axes == tuple(range(rank - len(b_axes), rank)):
                    inner_expr = _product(node_dims[node.inputs[0]])
                    text.pop()
                    text.extend(
                        [
                            f"  const std::size_t b_inner = {inner_expr};",
                            "  for (std::size_t position = blockIdx.x * blockDim.x + threadIdx.x; position < size;",
                            "       position += static_cast<std::size_t>(blockDim.x) * gridDim.x) {",
                            "    const double value = operand_0[position % b_inner];",
                            "    output[position] = value;",
                            "    if (!isfinite(value)) atomicExch(status, 1);",
                            "  }",
                            "}",
                        ]
                    )
                    continue
                if b_axes == tuple(range(len(b_axes))):
                    inner_expr = _product(dimensions[len(b_axes) :])
                    text.pop()
                    text.extend(
                        [
                            f"  const std::size_t b_inner = {inner_expr};",
                            "  for (std::size_t position = blockIdx.x * blockDim.x + threadIdx.x; position < size;",
                            "       position += static_cast<std::size_t>(blockDim.x) * gridDim.x) {",
                            "    const double value = operand_0[position / b_inner];",
                            "    output[position] = value;",
                            "    if (!isfinite(value)) atomicExch(status, 1);",
                            "  }",
                            "}",
                        ]
                    )
                    continue
            if node.op == "transpose" and dimensions:
                c_dims, c_axes = coalesce_symbolic_transpose(
                    dimensions,
                    tuple(node.attrs["axes"]),
                    combine=lambda run: _product(run),
                )
                c_rank = len(c_axes)
                if c_rank == 1:
                    text.extend(
                        [
                            "    const double value = operand_0[position];",
                            "    output[position] = value;",
                            "    if (!isfinite(value)) atomicExch(status, 1);",
                            "  }",
                            "}",
                        ]
                    )
                    continue
                # Decode only coalesced axes (hoisting coalesced dims outside loop).
                text.pop()
                for g in range(c_rank):
                    text.append(
                        f"  [[maybe_unused]] const std::size_t cg_{g} = {c_dims[g]};"
                    )
                text.append(
                    "  for (std::size_t position = blockIdx.x * blockDim.x + threadIdx.x; position < size;\n"
                    "       position += static_cast<std::size_t>(blockDim.x) * gridDim.x) {"
                )
                c_coords = [f"cc_{g}" for g in range(c_rank)]
                c_dim_vars = [f"cg_{g}" for g in range(c_rank)]
                text.extend(_emit_incremental_coords(c_dim_vars, c_coords, "    "))
                src_group_dims = [""] * c_rank
                src_coords = [""] * c_rank
                for out_ax, src_ax in enumerate(c_axes):
                    src_group_dims[src_ax] = f"cg_{out_ax}"
                    src_coords[src_ax] = f"cc_{out_ax}"
                text.extend(
                    [
                        f"    const double value = operand_0[{_address(src_coords, src_group_dims)}];",
                        "    output[position] = value;",
                        "    if (!isfinite(value)) atomicExch(status, 1);",
                        "  }",
                        "}",
                    ]
                )
                continue
            needs_coords = (
                node.op in ("einsum", "reduce", "transpose", "broadcast")
                or node in ao_tile_specs
                or _has_indexed_absorbed_child(node, absorbed)
            )
            if needs_coords:
                text.extend(_emit_incremental_coords(dimensions, coordinates, "    "))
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
                ordered_sums: (
                    dict[
                        tuple[str, ...],
                        list[tuple[str, tuple[int, int], tuple[_OperandAccess, ...]]],
                    ]
                    | None
                ) = {} if (split_spec is not None or tile is not None) else None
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
                    sums: dict[
                        tuple[str, ...],
                        list[tuple[str, tuple[int, int], tuple[_OperandAccess, ...]]],
                    ]
                    | None,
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
                        reduced_extents = tuple(
                            dimensions_by_label[label] for label in reduced
                        )
                        # Independent same-extent single- and multi-axis sums can
                        # share loop nests and deduplicate operand loads while
                        # advancing every accumulator in exact ascending order.
                        interleave = sums is not None and bool(reduced)
                        if interleave:
                            loop_vars = (
                                ("inner",)
                                if len(reduced) == 1
                                else tuple(f"inner_{k}" for k in range(len(reduced)))
                            )
                        else:
                            loop_vars = tuple(
                                f"{identifier}_reduction_{label}" for label in reduced
                            )
                        for label, coordinate in zip(reduced, loop_vars, strict=True):
                            label_coordinates[label] = coordinate
                        coeff_pair: tuple[int, int] = (
                            (1, 1)
                            if source.op == "reduce"
                            else source.attrs["coefficient"]
                        )
                        operand_accesses = tuple(
                            (
                                pointers[operand],
                                tuple(
                                    label_coordinates[label] for label in source_labels
                                ),
                                dims_map[operand],
                            )
                            for operand, source_labels in zip(
                                source.inputs, labels, strict=True
                            )
                        )
                        if tile_builder is not None:
                            if (
                                not interleave
                                or len(reduced) != 1
                                or dimensions_by_label[reduced[0]] != "shape.nao"
                            ):
                                raise ValueError(
                                    "tiled AO adjoints require one ordered AO sum"
                                )
                            tile_builder.add(source, identifier, _factor(coeff_pair))
                        if interleave and sums is not None:
                            sums.setdefault(reduced_extents, []).append(
                                (identifier, coeff_pair, operand_accesses)
                            )
                        elif reduced:
                            text.extend(
                                _emit_reduction_loop_nest(
                                    indent="    ",
                                    loop_vars=loop_vars,
                                    loop_extents=reduced_extents,
                                    accumulators=[
                                        (identifier, coeff_pair, operand_accesses)
                                    ],
                                    prefix=identifier,
                                )
                            )
                        else:
                            raw_terms = [
                                f"{ptr}[{_address(coord_tuple, dim_tuple)}]"
                                for ptr, coord_tuple, dim_tuple in operand_accesses
                            ]
                            text.append(f"    double {identifier} = 0.0;")
                            text.append(
                                f"      {identifier} += {_scale_product(coeff_pair, raw_terms)};"
                            )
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
                        value = _factor(literals[0])
                    elif source.op == "multiply":
                        value = " * ".join(arguments)
                    else:
                        value = "0.0 + " + " + ".join(
                            argument
                            if _is_unit_factor(coefficient)
                            else f"{_factor(coefficient)} * {argument}"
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
                    group_idx = 0
                    for reduced_extents, sums in ordered_sums.items():
                        loop_vars = (
                            ("inner",)
                            if len(reduced_extents) == 1
                            else tuple(
                                f"inner_{k}" for k in range(len(reduced_extents))
                            )
                        )
                        # Split interleaved accumulators according to the
                        # register-budget pass instead of holding all terms live.
                        for start in range(0, len(sums), acc_limit):
                            group = sums[start : start + acc_limit]
                            text.extend(
                                _emit_reduction_loop_nest(
                                    indent="    ",
                                    loop_vars=loop_vars,
                                    loop_extents=reduced_extents,
                                    accumulators=group,
                                    prefix=f"g{group_idx}",
                                )
                            )
                            group_idx += 1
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
                expression = f"operand_0[{_address(input_coordinates, node_dims[node.inputs[0]])}]"
            elif node.op == "broadcast":
                input_coordinates = [coordinates[axis] for axis in node.attrs["axes"]]
                expression = f"operand_0[{_address(input_coordinates, node_dims[node.inputs[0]])}]"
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
                coeff_pair = (
                    (1, 1) if node.op == "reduce" else node.attrs["coefficient"]
                )
                if reduced:
                    loop_vars = tuple(f"reduction_{label}" for label in reduced)
                    loop_extents = tuple(label_dimensions[label] for label in reduced)
                    for label, coordinate in zip(reduced, loop_vars, strict=True):
                        label_coordinates[label] = coordinate
                    operand_accesses = tuple(
                        (
                            f"operand_{operand}",
                            tuple(label_coordinates[label] for label in source_labels),
                            node_dims[source],
                        )
                        for operand, (source, source_labels) in enumerate(
                            zip(node.inputs, labels, strict=True)
                        )
                    )
                    text.extend(
                        _emit_reduction_loop_nest(
                            indent="    ",
                            loop_vars=loop_vars,
                            loop_extents=loop_extents,
                            accumulators=[("sum", coeff_pair, operand_accesses)],
                            prefix=f"r{index}",
                        )
                    )
                else:
                    raw_terms = [
                        f"operand_{operand}[{_address([label_coordinates[label] for label in source_labels], node_dims[source])}]"
                        for operand, (source, source_labels) in enumerate(
                            zip(node.inputs, labels, strict=True)
                        )
                    ]
                    text.append("    double sum = 0.0;")
                    text.append(
                        f"      sum += {_scale_product(coeff_pair, raw_terms)};"
                    )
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
            elif node in tiled_transposes:
                outer_expr, n_in_expr, n_out_expr, _, _ = tiled_transposes[node]
                tr_grid = (
                    "dim3(static_cast<unsigned>(tr_tiles < 65535 ? tr_tiles : 65535), lanes.count)"
                    if batched and node in varying
                    else "static_cast<unsigned>(tr_tiles < 65535 ? tr_tiles : 65535)"
                )
                text.append(f"""
#ifdef __CUDACC__
  if (sizes[{index}]{shared_guard} && ({n_in_expr}) >= 16 && ({n_out_expr}) >= 16) {{
    const std::size_t tr_tiles = ({outer_expr}) * ((({n_in_expr}) + 31) / 32) * ((({n_out_expr}) + 31) / 32);
    {name}_node_{index}_transpose<<<{tr_grid}, 256, 0, stream>>>(
        shape, tr_tiles, {operands}, {pointers[node]}, status{lane_offsets});
    if ((error = cudaGetLastError()) != cudaSuccess) return error;
  }} else
#endif""")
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
