"""Build-time, runtime-sized FP64 TensorIR lowering into a borrowed CPU arena.

Shares the composable middle-end pass pipeline in ``affine_passes.py`` (exact
CSE, elementwise fusion, liveness/cross-size arena reuse, and race-free in-place
``add`` donation) while preserving every definition (including AD primal
validation), original equation identity, transactional overlap/finite guards,
and optional SIMD-ordered binary contractions.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from fractions import Fraction
from math import isfinite
from typing import TYPE_CHECKING

from .affine_passes import (
    AFFINE_BASELINE_POLICY,
    AffineSchedulePolicy,
    matrix_axes,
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
    sum_weighted_terms as _sum_weighted_terms,
)
from .cuda_affine import emit_affine_work
from .transpose_lowering import coalesce_symbolic_transpose

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from .ir import Node
    from .program import Program


def _contiguous_group_stride(
    operand_labels: tuple[int, ...],
    operand_dims: tuple[str, ...],
    group: tuple[int, ...],
) -> str | None:
    """Return the trailing stride of a contiguous label group, or ``None`` if split."""
    if not group:
        return "0"
    m = len(group)
    for pos in range(len(operand_labels) - m + 1):
        if operand_labels[pos : pos + m] == group:
            return _product(operand_dims[pos + m :])
    return None


@dataclass(frozen=True)
class _BinaryContractionSpec:
    """Typed descriptor for a contiguous (optionally batched/scaled) 2-panel contraction."""

    has_batch: bool
    batch: str
    rows: str
    columns: str
    reductions: str
    left_ptr: str
    left_batch: str
    left_row: str
    left_col: str
    left_red: str
    right_ptr: str
    right_batch: str
    right_row: str
    right_col: str
    right_red: str
    unit_scale: bool
    coeff_pair: tuple[int, int]


def _binary_contraction_spec(
    node: Node,
    positions: Mapping[Node, int],
    node_dims: Mapping[Node, tuple[str, ...]],
) -> _BinaryContractionSpec | None:
    """Classify a contiguous 2-panel (optionally batched/scaled) contraction for SIMD/blocked lowering."""
    if node.op != "einsum" or len(node.inputs) != 2:
        return None
    axes = matrix_axes(node)
    if axes is None:
        return None
    batch_group, lhs_free, rhs_free, inner_group = axes
    labels = node.attrs["labels"]
    output = node.attrs["output"]
    if output == batch_group + lhs_free + rhs_free:
        row_group, col_group = lhs_free, rhs_free
    elif output == batch_group + rhs_free + lhs_free:
        row_group, col_group = rhs_free, lhs_free
    else:
        return None
    label_extents: dict[int, str] = {}
    for source, source_labels in zip(node.inputs, labels, strict=True):
        for label, extent in zip(source_labels, node_dims[source], strict=True):
            if label in label_extents and label_extents[label] != extent:
                raise ValueError(
                    "host affine contraction binds one label to different runtime spaces"
                )
            label_extents[label] = extent
    lhs_node, rhs_node = node.inputs
    lhs_labels, rhs_labels = labels
    lhs_dims, rhs_dims = node_dims[lhs_node], node_dims[rhs_node]

    def operand_strides(
        op_labels: tuple[int, ...], op_dims: tuple[str, ...]
    ) -> tuple[str, str, str, str] | None:
        op_set = set(op_labels)
        out: list[str] = []
        for grp in (batch_group, row_group, col_group, inner_group):
            if not grp or not (set(grp) & op_set):
                out.append("0")
            else:
                stride = _contiguous_group_stride(op_labels, op_dims, grp)
                if stride is None:
                    return None
                out.append(stride)
        return out[0], out[1], out[2], out[3]

    lhs_strides = operand_strides(lhs_labels, lhs_dims)
    rhs_strides = operand_strides(rhs_labels, rhs_dims)
    if lhs_strides is None or rhs_strides is None:
        return None
    coeff_pair = node.attrs["coefficient"]
    return _BinaryContractionSpec(
        has_batch=bool(batch_group),
        batch=_product([label_extents[lbl] for lbl in batch_group]),
        rows=_product([label_extents[lbl] for lbl in row_group]),
        columns=_product([label_extents[lbl] for lbl in col_group]),
        reductions=_product([label_extents[lbl] for lbl in inner_group]),
        left_ptr=f"value_{positions[lhs_node]}",
        left_batch=lhs_strides[0],
        left_row=lhs_strides[1],
        left_col=lhs_strides[2],
        left_red=lhs_strides[3],
        right_ptr=f"value_{positions[rhs_node]}",
        right_batch=rhs_strides[0],
        right_row=rhs_strides[1],
        right_col=rhs_strides[2],
        right_red=rhs_strides[3],
        unit_scale=Fraction(*coeff_pair) == 1,
        coeff_pair=coeff_pair,
    )


def _emit_host_reduction_nest(
    *,
    indent: str,
    loop_vars: tuple[str, ...],
    loop_extents: tuple[str, ...],
    coeff_pair: tuple[int, int],
    coeff_literal: str,
    operands: Sequence[tuple[str, tuple[str, ...], tuple[str, ...]]],
    prefix: str,
) -> list[str]:
    """Emit a hoisted, bit-exact host reduction loop nest without inner address re-computation."""
    depth = len(loop_vars)
    loop_index = {var: idx for idx, var in enumerate(loop_vars)}
    base_decls: list[list[str]] = [[] for _ in range(depth + 1)]
    load_decls: list[list[str]] = [[] for _ in range(depth + 1)]
    base_cache: dict[tuple[int, str], str] = {}
    stride_cache: dict[str, str] = {}
    operand_exprs: list[str] = []
    base_counter = 0
    stride_counter = 0
    load_counter = 0

    def get_base_ref(level: int, terms: tuple[tuple[str, str], ...]) -> str:
        nonlocal base_counter
        if len(terms) == 1 and terms[0][1] == "1":
            return terms[0][0]
        expr = _sum_weighted_terms(terms)
        key = (level, expr)
        if key not in base_cache:
            var_name = f"{prefix}_b{base_counter}"
            base_counter += 1
            base_cache[key] = var_name
            base_decls[level].append(f"const std::size_t {var_name} = {expr};")
        return base_cache[key]

    def get_stride_ref(strides: tuple[str, ...]) -> str:
        nonlocal stride_counter
        expr = " + ".join(strides)
        if expr == "1" or (len(strides) == 1 and " " not in expr):
            return expr
        if expr not in stride_cache:
            var_name = f"{prefix}_s{stride_counter}"
            stride_counter += 1
            stride_cache[expr] = var_name
            base_decls[0].append(f"const std::size_t {var_name} = {expr};")
        return stride_cache[expr]

    for ptr, coord_exprs, dim_exprs in operands:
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
        if level < depth:
            load_var = f"{prefix}_v{load_counter}"
            load_counter += 1
            load_decls[level].append(f"const double {load_var} = {raw_load};")
            operand_exprs.append(load_var)
        else:
            operand_exprs.append(raw_load)

    lines: list[str] = [f"{indent}double sum = 0.0;"]
    for decl in base_decls[0]:
        lines.append(f"{indent}{decl}")
    for decl in load_decls[0]:
        lines.append(f"{indent}{decl}")
    for d in range(depth):
        cur = indent + " " * d
        lines.append(
            f"{cur}for (std::size_t {loop_vars[d]} = 0; {loop_vars[d]} < {loop_extents[d]}; ++{loop_vars[d]}) {{"
        )
        body_ind = cur + " "
        for decl in base_decls[d + 1]:
            lines.append(f"{body_ind}{decl}")
        for decl in load_decls[d + 1]:
            lines.append(f"{body_ind}{decl}")
    inner_ind = indent + " " * depth
    if not operand_exprs:
        rhs = coeff_literal
    elif Fraction(*coeff_pair) == 1:
        rhs = " * ".join(operand_exprs)
    else:
        rhs = " * ".join((coeff_literal, *operand_exprs))
    lines.append(f"{inner_ind}sum += {rhs};")
    for d in range(depth - 1, -1, -1):
        lines.append(f"{indent + ' ' * d}}}")
    return lines


_CONTRACT_2D_HELPER = r"""
inline bool contract_parallel(std::size_t rows, std::size_t columns,
                              std::size_t reductions) noexcept {
  if (rows < 4 || !columns || !reductions) return false;
  constexpr std::size_t kThreshold = 32768;
  if (rows >= kThreshold || columns >= kThreshold || reductions >= kThreshold) return true;
  const std::size_t rc = rows * columns;
  return rc >= kThreshold || rc * reductions >= kThreshold;
}

template <bool UnitScale>
inline void contract_2d(std::size_t rows, std::size_t columns, std::size_t reductions,
                        double scale, const double* left, std::size_t left_row,
                        std::size_t left_col, std::size_t left_red, const double* right,
                        std::size_t right_row, std::size_t right_col, std::size_t right_red,
                        double* output) noexcept {
  if (!rows || !columns) return;
  if (!reductions) {
    std::fill_n(output, rows * columns, 0.0);
    return;
  }
  const auto mul = [scale](double a, double b) noexcept -> double {
    return UnitScale ? a * b : (scale * a) * b;
  };
  if (rows >= 4 && columns >= 4 && ((!left_col && !right_row) || (!left_row && !right_col))) {
    const std::size_t row_blocks = rows / 4;
    if (!left_col && !right_row) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (row_blocks >= 2 && contract_parallel(rows, columns, reductions))
#endif
      for (std::size_t block = 0; block < row_blocks; ++block) {
        const std::size_t r = block * 4;
        std::size_t c = 0;
        for (; columns - c >= 4; c += 4) {
          double s00 = 0.0, s01 = 0.0, s02 = 0.0, s03 = 0.0;
          double s10 = 0.0, s11 = 0.0, s12 = 0.0, s13 = 0.0;
          double s20 = 0.0, s21 = 0.0, s22 = 0.0, s23 = 0.0;
          double s30 = 0.0, s31 = 0.0, s32 = 0.0, s33 = 0.0;
          const std::size_t lb0 = r * left_row, lb1 = (r + 1) * left_row;
          const std::size_t lb2 = (r + 2) * left_row, lb3 = (r + 3) * left_row;
          const std::size_t rb0 = c * right_col, rb1 = (c + 1) * right_col;
          const std::size_t rb2 = (c + 2) * right_col, rb3 = (c + 3) * right_col;
          for (std::size_t k = 0; k < reductions; ++k) {
            const std::size_t lk = k * left_red, rk = k * right_red;
            const double a0 = UnitScale ? left[lb0 + lk] : scale * left[lb0 + lk];
            const double a1 = UnitScale ? left[lb1 + lk] : scale * left[lb1 + lk];
            const double a2 = UnitScale ? left[lb2 + lk] : scale * left[lb2 + lk];
            const double a3 = UnitScale ? left[lb3 + lk] : scale * left[lb3 + lk];
            const double b0 = right[rb0 + rk], b1 = right[rb1 + rk];
            const double b2 = right[rb2 + rk], b3 = right[rb3 + rk];
            s00 += a0 * b0; s01 += a0 * b1; s02 += a0 * b2; s03 += a0 * b3;
            s10 += a1 * b0; s11 += a1 * b1; s12 += a1 * b2; s13 += a1 * b3;
            s20 += a2 * b0; s21 += a2 * b1; s22 += a2 * b2; s23 += a2 * b3;
            s30 += a3 * b0; s31 += a3 * b1; s32 += a3 * b2; s33 += a3 * b3;
          }
          output[r * columns + c] = s00; output[r * columns + c + 1] = s01;
          output[r * columns + c + 2] = s02; output[r * columns + c + 3] = s03;
          output[(r + 1) * columns + c] = s10; output[(r + 1) * columns + c + 1] = s11;
          output[(r + 1) * columns + c + 2] = s12; output[(r + 1) * columns + c + 3] = s13;
          output[(r + 2) * columns + c] = s20; output[(r + 2) * columns + c + 1] = s21;
          output[(r + 2) * columns + c + 2] = s22; output[(r + 2) * columns + c + 3] = s23;
          output[(r + 3) * columns + c] = s30; output[(r + 3) * columns + c + 1] = s31;
          output[(r + 3) * columns + c + 2] = s32; output[(r + 3) * columns + c + 3] = s33;
        }
        for (std::size_t off = 0; off < 4; ++off)
          for (std::size_t tc = c; tc < columns; ++tc) {
            double sum = 0.0;
            const std::size_t lb = (r + off) * left_row;
            const std::size_t rb = tc * right_col;
            for (std::size_t k = 0; k < reductions; ++k)
              sum += mul(left[lb + k * left_red], right[rb + k * right_red]);
            output[(r + off) * columns + tc] = sum;
          }
      }
    } else {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (row_blocks >= 2 && contract_parallel(rows, columns, reductions))
#endif
      for (std::size_t block = 0; block < row_blocks; ++block) {
        const std::size_t r = block * 4;
        std::size_t c = 0;
        for (; columns - c >= 4; c += 4) {
          double s00 = 0.0, s01 = 0.0, s02 = 0.0, s03 = 0.0;
          double s10 = 0.0, s11 = 0.0, s12 = 0.0, s13 = 0.0;
          double s20 = 0.0, s21 = 0.0, s22 = 0.0, s23 = 0.0;
          double s30 = 0.0, s31 = 0.0, s32 = 0.0, s33 = 0.0;
          const std::size_t lb0 = c * left_col, lb1 = (c + 1) * left_col;
          const std::size_t lb2 = (c + 2) * left_col, lb3 = (c + 3) * left_col;
          const std::size_t rb0 = r * right_row, rb1 = (r + 1) * right_row;
          const std::size_t rb2 = (r + 2) * right_row, rb3 = (r + 3) * right_row;
          for (std::size_t k = 0; k < reductions; ++k) {
            const std::size_t lk = k * left_red, rk = k * right_red;
            const double a0 = UnitScale ? left[lb0 + lk] : scale * left[lb0 + lk];
            const double a1 = UnitScale ? left[lb1 + lk] : scale * left[lb1 + lk];
            const double a2 = UnitScale ? left[lb2 + lk] : scale * left[lb2 + lk];
            const double a3 = UnitScale ? left[lb3 + lk] : scale * left[lb3 + lk];
            const double b0 = right[rb0 + rk], b1 = right[rb1 + rk];
            const double b2 = right[rb2 + rk], b3 = right[rb3 + rk];
            s00 += a0 * b0; s01 += a1 * b0; s02 += a2 * b0; s03 += a3 * b0;
            s10 += a0 * b1; s11 += a1 * b1; s12 += a2 * b1; s13 += a3 * b1;
            s20 += a0 * b2; s21 += a1 * b2; s22 += a2 * b2; s23 += a3 * b2;
            s30 += a0 * b3; s31 += a1 * b3; s32 += a2 * b3; s33 += a3 * b3;
          }
          output[r * columns + c] = s00; output[r * columns + c + 1] = s01;
          output[r * columns + c + 2] = s02; output[r * columns + c + 3] = s03;
          output[(r + 1) * columns + c] = s10; output[(r + 1) * columns + c + 1] = s11;
          output[(r + 1) * columns + c + 2] = s12; output[(r + 1) * columns + c + 3] = s13;
          output[(r + 2) * columns + c] = s20; output[(r + 2) * columns + c + 1] = s21;
          output[(r + 2) * columns + c + 2] = s22; output[(r + 2) * columns + c + 3] = s23;
          output[(r + 3) * columns + c] = s30; output[(r + 3) * columns + c + 1] = s31;
          output[(r + 3) * columns + c + 2] = s32; output[(r + 3) * columns + c + 3] = s33;
        }
        for (std::size_t off = 0; off < 4; ++off)
          for (std::size_t tc = c; tc < columns; ++tc) {
            double sum = 0.0;
            const std::size_t lb = tc * left_col;
            const std::size_t rb = (r + off) * right_row;
            for (std::size_t k = 0; k < reductions; ++k)
              sum += mul(left[lb + k * left_red], right[rb + k * right_red]);
            output[(r + off) * columns + tc] = sum;
          }
      }
    }
    for (std::size_t r = row_blocks * 4; r < rows; ++r)
      for (std::size_t c = 0; c < columns; ++c) {
        double sum = 0.0;
        const std::size_t lb = r * left_row + c * left_col;
        const std::size_t rb = r * right_row + c * right_col;
        for (std::size_t k = 0; k < reductions; ++k)
          sum += mul(left[lb + k * left_red], right[rb + k * right_red]);
        output[r * columns + c] = sum;
      }
    return;
  }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (contract_parallel(rows, columns, reductions))
#endif
  for (std::size_t r = 0; r < rows; ++r)
    for (std::size_t c = 0; c < columns; ++c) {
      double sum = 0.0;
      const std::size_t lb = r * left_row + c * left_col;
      const std::size_t rb = r * right_row + c * right_col;
      for (std::size_t k = 0; k < reductions; ++k)
        sum += mul(left[lb + k * left_red], right[rb + k * right_red]);
      output[r * columns + c] = sum;
    }
}
"""


def emit_affine_host(
    programs: Mapping[str, Program],
    *,
    namespace: str,
    extents: Mapping[str, str],
    ordered_binary_contractions: bool = False,
    schedule: AffineSchedulePolicy | None = None,
    cse: bool | None = None,
    fuse_elementwise: bool | None = None,
    reuse_intermediate_storage: bool | None = None,
    cross_size_arena_reuse: bool | None = None,
    inplace_add: bool | None = None,
) -> str:
    """Emit checked host kernels with exact runtime shapes and no aliasing.

    Only full-range FP64 input, uniform constant, add/multiply, einsum,
    sum-reduction, transpose and broadcast are admitted. Empty reductions are
    zero. One borrowed workspace contains all materialized non-input nodes
    (optionally compacted via liveness/cross-size arena reuse and elementwise
    fusion); outputs publish only after every input and intermediate passes its
    finite check. ``Program.equation`` always retains the original mathematical
    ``program.logical_hash`` regardless of middle-end scheduling passes.
    """
    if type(ordered_binary_contractions) is not bool:
        raise TypeError("ordered_binary_contractions must be an explicit boolean")
    if schedule is not None and not isinstance(schedule, AffineSchedulePolicy):
        raise TypeError("schedule must be an AffineSchedulePolicy or None")
    if not programs or any(
        re.fullmatch(r"[A-Za-z_]\w*", name, flags=re.ASCII) is None
        for name in (namespace, *programs, *extents.values())
    ):
        raise ValueError(
            "host affine lowering requires nonempty identifier-named bindings"
        )

    base = AFFINE_BASELINE_POLICY if schedule is None else schedule
    updates: dict[str, bool] = {}
    for key, value in (
        ("cse", cse),
        ("fuse_elementwise", fuse_elementwise),
        ("reuse_intermediate_storage", reuse_intermediate_storage),
        ("cross_size_arena_reuse", cross_size_arena_reuse),
        ("inplace_add", inplace_add),
    ):
        if value is not None:
            updates[key] = value
    # Host lowering keeps contractions materialized so ordered_binary_contractions
    # SIMD kernels stay eligible and does not use CUDA tiling/cooperative passes.
    policy = replace(
        base,
        **updates,
        fuse_contraction_epilogues=False,
        fuse_io=False,
        parallel_scalar_reduction=False,
        parallel_output_reduction=False,
        tiled_matrix_products=False,
        tiled_ao_adjoints=False,
        interleave_epilogue_reductions=False,
    )

    def coefficient(pair: tuple[int, int]) -> str:
        value = Fraction(*pair)
        literal = float(value)
        if not isfinite(literal):
            raise ValueError("host affine coefficient is not finite FP64")
        return literal.hex()

    # Pre-plan all programs so header-level helpers (like contract_2d) are
    # emitted only when referenced, keeping generated headers warning-free.
    plans = {
        name: plan_affine_schedule(
            original_program,
            name=name,
            extents=extents,
            backend="host",
            policy=policy,
            allow_symmetries=False,
        )
        for name, original_program in sorted(programs.items())
    }
    binary_specs: dict[tuple[str, int], _BinaryContractionSpec] = {}
    for name, plan in plans.items():
        for index, node in enumerate(plan.nodes):
            if node.op == "input" or node in plan.absorbed:
                continue
            spec = _binary_contraction_spec(node, plan.positions, plan.node_dims)
            if spec is not None:
                binary_specs[(name, index)] = spec

    text = [
        "#pragma once",
        *(
            ['#include "tensor/ordered_binary_contraction.hpp"']
            if ordered_binary_contractions
            else []
        ),
        "#include <algorithm>",
        "#include <array>",
        "#include <cmath>",
        "#include <cstddef>",
        "#include <cstdint>",
        "#include <initializer_list>",
        "#include <limits>",
        "#include <span>",
        "#include <string_view>",
        f"namespace {namespace} {{",
        "struct Extents { "
        + " ".join(
            "std::size_t " + field + "{};" for field in sorted(set(extents.values()))
        )
        + " };",
        "enum class Status { success, invalid_binding, workspace_limit, nonfinite };",
        "struct Input { const double* data{}; std::size_t elements{}; };",
        "struct Output { double* data{}; std::size_t elements{}; };",
        r"""
inline bool extent_product(std::initializer_list<std::size_t> dimensions,
                           std::size_t& size) noexcept {
  size = 1;
  for (auto extent : dimensions) {
    if (extent && size > std::numeric_limits<std::size_t>::max() / extent) return false;
    size *= extent;
  }
  return size <= static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()) / sizeof(double);
}
inline bool reserve_slot(std::initializer_list<std::size_t> capacities,
                         std::size_t& offset, std::size_t& elements) noexcept {
  std::size_t size = 0;
  for (auto candidate : capacities)
    if (candidate > size) size = candidate;
  offset = elements;
  if (size > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()) / sizeof(double) - elements)
    return false;
  elements += size;
  return true;
}
inline bool overlap(const double* first, std::size_t first_count,
                    const double* second, std::size_t second_count) noexcept {
  if (!first_count || !second_count) return false;
  const auto left = reinterpret_cast<std::uintptr_t>(first);
  const auto right = reinterpret_cast<std::uintptr_t>(second);
  return left <= right ? right - left < first_count * sizeof(double)
                       : left - right < second_count * sizeof(double);
}
inline bool finite(const double* values, std::size_t size) noexcept {
  int bad = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(|:bad) if (size >= 32768)
#endif
  for (std::size_t position = 0; position < size; ++position)
    bad |= !std::isfinite(values[position]) ? 1 : 0;
  return !bad;
}
inline bool aligned(const double* values) noexcept {
  return reinterpret_cast<std::uintptr_t>(values) % alignof(double) == 0;
}
""",
        *([_CONTRACT_2D_HELPER] if binary_specs else []),
    ]
    metadata = []
    for name, plan in plans.items():
        program = plan.program
        nodes = plan.nodes
        positions = plan.positions
        inputs = plan.inputs
        node_dims = plan.node_dims
        absorbed = plan.absorbed
        kernel_inputs = plan.kernel_inputs
        arena = plan.arena
        outputs = tuple(program.outputs.items())

        text.extend(
            [
                f"inline bool layout_{name}(Extents shape, std::size_t* sizes, std::size_t* offsets, std::size_t& count) noexcept {{",
                " (void)shape; count = 0;",
            ]
        )
        for index, node in enumerate(nodes):
            text.append(
                f" if (!extent_product({{{', '.join(node_dims[node])}}}, sizes[{index}])) return false;"
            )
            text.append(f" offsets[{index}] = 0;")
        for slot in arena.shared_slots:
            caps = ", ".join(f"sizes[{idx}]" for idx in slot.representative_indices)
            slot_var = f"slot_{slot.slot_id}"
            text.append(f" std::size_t {slot_var} = 0;")
            text.append(
                f" if (!reserve_slot({{{caps}}}, {slot_var}, count)) return false;"
            )
            for idx in slot.member_indices:
                text.append(f" offsets[{idx}] = {slot_var};")
        text.extend(
            [
                " return true; }",
                f"inline bool workspace_{name}(Extents shape, std::size_t& bytes) noexcept {{",
                f" std::size_t sizes[{len(nodes)}]{{}}, offsets[{len(nodes)}]{{}}, count{{}}; bytes = 0;",
                f" if (!layout_{name}(shape, sizes, offsets, count)) return false;",
                " bytes = count * sizeof(double); return true; }",
                f"inline Status evaluate_{name}(Extents shape, std::span<const Input> inputs, std::span<const Output> outputs, std::span<double> arena) noexcept {{",
                f" std::size_t sizes[{len(nodes)}]{{}}, offsets[{len(nodes)}]{{}}, count{{}};",
                f" if (inputs.size() != {len(inputs)} || outputs.size() != {len(outputs)} ||",
                f"     !layout_{name}(shape, sizes, offsets, count)) return Status::invalid_binding;",
                " if (arena.size() < count || (count && !arena.data())) return Status::workspace_limit;",
                " if (count && !aligned(arena.data())) return Status::invalid_binding;",
            ]
        )
        for slot_index, node in enumerate(inputs):
            text.append(
                f" if (inputs[{slot_index}].elements != sizes[{positions[node]}] || "
                f"(inputs[{slot_index}].elements && (!inputs[{slot_index}].data || !aligned(inputs[{slot_index}].data)))) return Status::invalid_binding;"
            )
        for slot_index, (_, node) in enumerate(outputs):
            text.append(
                f" if (outputs[{slot_index}].elements != sizes[{positions[node]}] || "
                f"(outputs[{slot_index}].elements && (!outputs[{slot_index}].data || !aligned(outputs[{slot_index}].data)))) return Status::invalid_binding;"
            )
        text.append(r"""
 for (const auto& input : inputs)
   if (overlap(input.data, input.elements, arena.data(), count)) return Status::invalid_binding;
 for (std::size_t slot = 0; slot < outputs.size(); ++slot) {
   const auto& output = outputs[slot];
   if (overlap(output.data, output.elements, arena.data(), count)) return Status::invalid_binding;
   for (const auto& input : inputs)
     if (overlap(input.data, input.elements, output.data, output.elements)) return Status::invalid_binding;
   for (std::size_t prior = 0; prior < slot; ++prior)
     if (overlap(output.data, output.elements, outputs[prior].data, outputs[prior].elements))
       return Status::invalid_binding;
 }
 for (const auto& input : inputs)
   if (!finite(input.data, input.elements)) return Status::nonfinite;
""")
        for slot_index, node in enumerate(inputs):
            text.append(
                f" const double* value_{positions[node]} = inputs[{slot_index}].data;"
            )
        for index, node in enumerate(nodes):
            if node.op == "input" or node in absorbed:
                continue
            text.append(f" double* value_{index} = arena.data() + offsets[{index}];")
            spec = binary_specs.get((name, index))
            if spec is not None:
                unit_scale = spec.unit_scale
                scale_lit = coefficient(spec.coeff_pair)
                has_batch = spec.has_batch
                batch_ext = spec.batch
                rows_ext = spec.rows
                cols_ext = spec.columns
                red_ext = spec.reductions
                l_ptr = spec.left_ptr
                r_ptr = spec.right_ptr
                l_b, l_r, l_c, l_k = (
                    spec.left_batch,
                    spec.left_row,
                    spec.left_col,
                    spec.left_red,
                )
                r_b, r_r, r_c, r_k = (
                    spec.right_batch,
                    spec.right_row,
                    spec.right_col,
                    spec.right_red,
                )
                unit_flag = "true" if unit_scale else "false"
                if has_batch:
                    lhs_arg = (
                        f"(({red_ext}) != 0 ? {l_ptr} + batch * ({l_b}) : {l_ptr})"
                        if l_b != "0"
                        else l_ptr
                    )
                    rhs_arg = (
                        f"(({red_ext}) != 0 ? {r_ptr} + batch * ({r_b}) : {r_ptr})"
                        if r_b != "0"
                        else r_ptr
                    )
                    out_arg = f"value_{index} + batch * (({rows_ext}) * ({cols_ext}))"
                    loop_open = [
                        f" if (sizes[{index}]) for (std::size_t batch = 0; batch < {batch_ext}; ++batch) {{"
                    ]
                    loop_close = [" }"]
                else:
                    lhs_arg, rhs_arg, out_arg = l_ptr, r_ptr, f"value_{index}"
                    loop_open, loop_close = [], []
                fallback_call = (
                    f"  contract_2d<{unit_flag}>({rows_ext}, {cols_ext}, {red_ext}, "
                    f"{scale_lit}, {lhs_arg}, {l_r}, {l_c}, {l_k}, "
                    f"{rhs_arg}, {r_r}, {r_c}, {r_k}, {out_arg});"
                )
                if ordered_binary_contractions:
                    if unit_scale:
                        simd_call = (
                            f"  ::generativeqc::tensor::ordered_binary_contraction::apply("
                            f"{rows_ext}, {cols_ext}, {red_ext}, "
                            f"{lhs_arg}, {l_r}, {l_c}, {l_k}, "
                            f"{rhs_arg}, {r_r}, {r_c}, {r_k}, {out_arg});"
                        )
                    else:
                        simd_call = (
                            f"  ::generativeqc::tensor::ordered_binary_contraction::apply_scaled("
                            f"{rows_ext}, {cols_ext}, {red_ext}, {scale_lit}, "
                            f"{lhs_arg}, {l_r}, {l_c}, {l_k}, "
                            f"{rhs_arg}, {r_r}, {r_c}, {r_k}, {out_arg});"
                        )
                    text.extend(
                        [
                            " if (::generativeqc::tensor::ordered_binary_contraction::available()) {",
                            *loop_open,
                            simd_call,
                            *loop_close,
                            " } else {",
                            *loop_open,
                            fallback_call,
                            *loop_close,
                            " }",
                            f" if (!finite(value_{index}, sizes[{index}])) return Status::nonfinite;",
                        ]
                    )
                else:
                    text.extend(
                        [
                            *loop_open,
                            fallback_call,
                            *loop_close,
                            f" if (!finite(value_{index}, sizes[{index}])) return Status::nonfinite;",
                        ]
                    )
                continue

            shape = node_dims[node]
            coordinates = [f"coordinate_{axis}" for axis in range(len(shape))]
            if node.op in ("constant", "add", "multiply"):
                # Hoist branchless finiteness tracking out of the loop so GCC/Clang
                # can auto-vectorize and OpenMP-parallelize fused elementwise chains
                # without a redundant second memory pass.
                text.extend(
                    [
                        " {",
                        "  int nonfinite = 0;",
                        "#ifdef _OPENMP",
                        f"#pragma omp parallel for schedule(static) reduction(|:nonfinite) if (sizes[{index}] >= 32768)",
                        "#endif",
                        f"  for (std::size_t position = 0; position < sizes[{index}]; ++position) {{",
                    ]
                )
                local_values = {
                    source: f"value_{positions[source]}[position]"
                    for source in kernel_inputs[node]
                }

                def emit_elementwise(
                    source: Node,
                    root: Node,
                    values: dict[Node, str],
                    positions_map: Mapping[Node, int],
                ) -> str:
                    if source in values:
                        return values[source]
                    identifier = f"fused_{positions_map[source]}"
                    args = [
                        emit_elementwise(child, root, values, positions_map)
                        for child in source.inputs
                    ]
                    if source.op == "constant":
                        literals = source.attrs["values"]
                        if not literals or len(set(literals)) != 1:
                            raise ValueError(
                                "host affine constants require uniform nonempty witness literals"
                            )
                        expr = coefficient(literals[0])
                    elif source.op == "multiply":
                        expr = " * ".join(args)
                    else:
                        expr = "0.0 + " + " + ".join(
                            arg
                            if Fraction(*weight) == 1
                            else f"{coefficient(weight)} * {arg}"
                            for weight, arg in zip(
                                source.attrs["coefficients"], args, strict=True
                            )
                        )
                    if source is root:
                        return expr
                    text.append(f"   const double {identifier} = {expr};")
                    text.append(
                        f"   nonfinite |= !std::isfinite({identifier}) ? 1 : 0;"
                    )
                    values[source] = identifier
                    return identifier

                expression = emit_elementwise(node, node, local_values, positions)
                text.extend(
                    [
                        f"   const double out_val = {expression};",
                        f"   value_{index}[position] = out_val;",
                        "   nonfinite |= !std::isfinite(out_val) ? 1 : 0;",
                        "  }",
                        "  if (nonfinite) return Status::nonfinite;",
                        " }",
                    ]
                )
                continue

            if node.op == "transpose":
                src_ptr = f"value_{positions[node.inputs[0]]}"
                axes = tuple(node.attrs["axes"])
                rank = len(shape)
                if rank == 0:
                    text.extend(
                        [
                            f" value_{index}[0] = {src_ptr}[0];",
                            f" if (!std::isfinite(value_{index}[0])) return Status::nonfinite;",
                        ]
                    )
                    continue
                c_dims, c_axes = coalesce_symbolic_transpose(
                    shape, axes, combine=lambda run: _product(run)
                )
                c_rank = len(c_axes)
                if c_rank == 1:
                    text.extend(
                        [
                            f" if (sizes[{index}]) {{",
                            "  int nonfinite = 0;",
                            "#ifdef _OPENMP",
                            f"#pragma omp parallel for schedule(static) reduction(|:nonfinite) if (sizes[{index}] >= 32768)",
                            "#endif",
                            f"  for (std::size_t i = 0; i < sizes[{index}]; ++i) {{",
                            f"   const double v = {src_ptr}[i];",
                            f"   value_{index}[i] = v;",
                            "   nonfinite |= !std::isfinite(v) ? 1 : 0;",
                            "  }",
                            "  if (nonfinite) return Status::nonfinite;",
                            " }",
                        ]
                    )
                elif (c_rank == 2 and c_axes == [1, 0]) or (
                    c_rank == 3 and c_axes == [0, 2, 1]
                ):
                    is_batched = c_rank == 3
                    b_expr = c_dims[0] if is_batched else "1"
                    m_expr = c_dims[1] if is_batched else c_dims[0]
                    n_expr = c_dims[2] if is_batched else c_dims[1]
                    text.extend(
                        [
                            f" if (sizes[{index}]) {{",
                            f"  const std::size_t tb = {b_expr};",
                            f"  const std::size_t tm = {m_expr};",
                            f"  const std::size_t tn = {n_expr};",
                            "  const std::size_t mat_sz = tm * tn;",
                            "  constexpr std::size_t kTrTile = 16;",
                            "  const std::size_t mt = (tm + kTrTile - 1) / kTrTile;",
                            "  const std::size_t nt = (tn + kTrTile - 1) / kTrTile;",
                            "  const std::size_t mnt = mt * nt;",
                            "  const std::size_t total_tiles = tb * mnt;",
                            "  int nonfinite = 0;",
                            "#ifdef _OPENMP",
                            f"#pragma omp parallel for schedule(static) reduction(|:nonfinite) if (sizes[{index}] >= 32768)",
                            "#endif",
                            "  for (std::size_t tile = 0; tile < total_tiles; ++tile) {",
                            "   const std::size_t bi = tile / mnt;",
                            "   const std::size_t rem = tile - bi * mnt;",
                            "   const std::size_t ti = rem / nt;",
                            "   const std::size_t tj = rem - ti * nt;",
                            "   const std::size_t i0 = ti * kTrTile;",
                            "   const std::size_t j0 = tj * kTrTile;",
                            "   const std::size_t i1 = i0 + kTrTile < tm ? i0 + kTrTile : tm;",
                            "   const std::size_t j1 = j0 + kTrTile < tn ? j0 + kTrTile : tn;",
                            f"   const double* s_mat = {src_ptr} + bi * mat_sz;",
                            f"   double* d_mat = value_{index} + bi * mat_sz;",
                            "   for (std::size_t i = i0; i < i1; ++i) {",
                            "    double* d_row = d_mat + i * tn;",
                            "    for (std::size_t j = j0; j < j1; ++j) {",
                            "     const double v = s_mat[j * tm + i];",
                            "     d_row[j] = v;",
                            "     nonfinite |= !std::isfinite(v) ? 1 : 0;",
                            "    }",
                            "   }",
                            "  }",
                            "  if (nonfinite) return Status::nonfinite;",
                            " }",
                        ]
                    )
                elif c_axes[-1] == c_rank - 1:
                    outer_rank = c_rank - 1
                    dim_decls = [
                        f"  const std::size_t cg_{g} = {c_dims[g]};"
                        for g in range(c_rank)
                    ]
                    src_group_dims = [""] * c_rank
                    src_coords = [""] * c_rank
                    for out_ax, src_ax in enumerate(c_axes):
                        src_group_dims[src_ax] = f"cg_{out_ax}"
                        src_coords[src_ax] = (
                            "0" if out_ax == outer_rank else f"c_{out_ax}"
                        )
                    src_base = _address(src_coords, src_group_dims)
                    dst_stride0 = _product([f"cg_{g}" for g in range(1, c_rank)])
                    text.extend(
                        [
                            f" if (sizes[{index}]) {{",
                            *dim_decls,
                            f"  const std::size_t inner_sz = cg_{outer_rank};",
                            f"  const std::size_t stride0 = {dst_stride0};",
                            "  int nonfinite = 0;",
                            "#ifdef _OPENMP",
                            f"#pragma omp parallel for schedule(static) reduction(|:nonfinite) if (sizes[{index}] >= 32768)",
                            "#endif",
                            "  for (std::size_t c_0 = 0; c_0 < cg_0; ++c_0) {",
                            "   std::size_t dst_off = c_0 * stride0;",
                        ]
                    )
                    ind = "   "
                    for ax in range(1, outer_rank):
                        text.append(
                            f"{ind}for (std::size_t c_{ax} = 0; c_{ax} < cg_{ax}; ++c_{ax}) {{"
                        )
                        ind += " "
                    text.extend(
                        [
                            f"{ind}const double* s_row = {src_ptr} + ({src_base});",
                            f"{ind}double* d_row = value_{index} + dst_off;",
                            f"{ind}for (std::size_t k = 0; k < inner_sz; ++k) {{",
                            f"{ind} const double v = s_row[k];",
                            f"{ind} d_row[k] = v;",
                            f"{ind} nonfinite |= !std::isfinite(v) ? 1 : 0;",
                            f"{ind}}}",
                            f"{ind}dst_off += inner_sz;",
                        ]
                    )
                    for ax in range(outer_rank - 1, 0, -1):
                        ind = ind[:-1]
                        text.append(f"{ind}}}")
                    text.extend(
                        [
                            "  }",
                            "  if (nonfinite) return Status::nonfinite;",
                            " }",
                        ]
                    )
                else:
                    dim_decls = [
                        f"  const std::size_t cg_{g} = {c_dims[g]};"
                        for g in range(c_rank)
                    ]
                    src_group_dims = [""] * c_rank
                    src_coords = [""] * c_rank
                    for out_ax, src_ax in enumerate(c_axes):
                        src_group_dims[src_ax] = f"cg_{out_ax}"
                        src_coords[src_ax] = f"c_{out_ax}"
                    src_idx = _address(src_coords, src_group_dims)
                    stride0 = _product([f"cg_{g}" for g in range(1, c_rank)])
                    text.extend(
                        [
                            f" if (sizes[{index}]) {{",
                            *dim_decls,
                            f"  const std::size_t stride0 = {stride0};",
                            "  int nonfinite = 0;",
                            "#ifdef _OPENMP",
                            f"#pragma omp parallel for schedule(static) reduction(|:nonfinite) if (sizes[{index}] >= 32768)",
                            "#endif",
                            "  for (std::size_t c_0 = 0; c_0 < cg_0; ++c_0) {",
                            "   std::size_t flat = c_0 * stride0;",
                        ]
                    )
                    ind = "   "
                    for ax in range(1, c_rank):
                        text.append(
                            f"{ind}for (std::size_t c_{ax} = 0; c_{ax} < cg_{ax}; ++c_{ax}) {{"
                        )
                        ind += " "
                    text.extend(
                        [
                            f"{ind}const double v = {src_ptr}[{src_idx}];",
                            f"{ind}value_{index}[flat++] = v;",
                            f"{ind}nonfinite |= !std::isfinite(v) ? 1 : 0;",
                        ]
                    )
                    for ax in range(c_rank - 1, 0, -1):
                        ind = ind[:-1]
                        text.append(f"{ind}}}")
                    text.extend(
                        [
                            "  }",
                            "  if (nonfinite) return Status::nonfinite;",
                            " }",
                        ]
                    )
                continue

            if node.op == "broadcast":
                src_node = node.inputs[0]
                src_idx_pos = positions[src_node]
                src_ptr = f"value_{src_idx_pos}"
                b_axes = tuple(node.attrs["axes"])
                rank = len(shape)
                if rank == 0:
                    text.extend(
                        [
                            f" value_{index}[0] = {src_ptr}[0];",
                            f" if (!std::isfinite(value_{index}[0])) return Status::nonfinite;",
                        ]
                    )
                elif not b_axes:
                    text.extend(
                        [
                            f" if (sizes[{index}]) {{",
                            f"  const double bval = {src_ptr}[0];",
                            "  if (!std::isfinite(bval)) return Status::nonfinite;",
                            "#ifdef _OPENMP",
                            f"#pragma omp parallel for schedule(static) if (sizes[{index}] >= 32768)",
                            "#endif",
                            f"  for (std::size_t i = 0; i < sizes[{index}]; ++i) value_{index}[i] = bval;",
                            " }",
                        ]
                    )
                elif b_axes == tuple(range(rank - len(b_axes), rank)):
                    outer_ext = _product(shape[: rank - len(b_axes)])
                    inner_ext = f"sizes[{src_idx_pos}]"
                    text.extend(
                        [
                            f" if (sizes[{index}]) {{",
                            f"  if (!finite({src_ptr}, {inner_ext})) return Status::nonfinite;",
                            f"  const std::size_t b_outer = {outer_ext};",
                            f"  const std::size_t b_inner = {inner_ext};",
                            "#ifdef _OPENMP",
                            f"#pragma omp parallel for schedule(static) if (sizes[{index}] >= 32768)",
                            "#endif",
                            "  for (std::size_t bi = 0; bi < b_outer; ++bi)",
                            f"   std::copy_n({src_ptr}, b_inner, value_{index} + bi * b_inner);",
                            " }",
                        ]
                    )
                elif b_axes == tuple(range(len(b_axes))):
                    outer_ext = f"sizes[{src_idx_pos}]"
                    inner_ext = _product(shape[len(b_axes) :])
                    text.extend(
                        [
                            f" if (sizes[{index}]) {{",
                            f"  if (!finite({src_ptr}, {outer_ext})) return Status::nonfinite;",
                            f"  const std::size_t b_outer = {outer_ext};",
                            f"  const std::size_t b_inner = {inner_ext};",
                            "#ifdef _OPENMP",
                            f"#pragma omp parallel for schedule(static) if (sizes[{index}] >= 32768)",
                            "#endif",
                            "  for (std::size_t bi = 0; bi < b_outer; ++bi)",
                            f"   std::fill_n(value_{index} + bi * b_inner, b_inner, {src_ptr}[bi]);",
                            " }",
                        ]
                    )
                else:
                    src_coords = [coordinates[axis] for axis in b_axes]
                    src_expr = f"{src_ptr}[{_address(src_coords, node_dims[src_node])}]"
                    stride0 = _product(shape[1:])
                    text.extend(
                        [
                            f" if (sizes[{index}]) {{",
                            f"  if (!finite({src_ptr}, sizes[{src_idx_pos}])) return Status::nonfinite;",
                            f"  const std::size_t stride0 = {stride0};",
                            "#ifdef _OPENMP",
                            f"#pragma omp parallel for schedule(static) if (sizes[{index}] >= 32768)",
                            "#endif",
                            f"  for (std::size_t {coordinates[0]} = 0; {coordinates[0]} < {shape[0]}; ++{coordinates[0]}) {{",
                            f"   std::size_t flat = {coordinates[0]} * stride0;",
                        ]
                    )
                    ind = "   "
                    for axis in range(1, rank):
                        text.append(
                            f"{ind}for (std::size_t {coordinates[axis]} = 0; {coordinates[axis]} < {shape[axis]}; ++{coordinates[axis]}) {{"
                        )
                        ind += " "
                    text.append(f"{ind}value_{index}[flat++] = {src_expr};")
                    for axis in range(rank - 1, 0, -1):
                        ind = ind[:-1]
                        text.append(f"{ind}}}")
                    text.extend(["  }", " }"])
                continue

            if node.op == "reduce":
                src_node = node.inputs[0]
                src_idx_pos = positions[src_node]
                src_ptr = f"value_{src_idx_pos}"
                src_dims = node_dims[src_node]
                src_rank = len(src_dims)
                red_axes = tuple(sorted(set(node.attrs["axes"])))
                if src_rank == 0:
                    text.extend(
                        [
                            f" value_{index}[0] = {src_ptr}[0];",
                            f" if (!std::isfinite(value_{index}[0])) return Status::nonfinite;",
                        ]
                    )
                    continue
                if len(red_axes) == src_rank:
                    # Full reduction to scalar: linear OpenMP sweep.
                    text.extend(
                        [
                            " {",
                            f"  const std::size_t r_sz = sizes[{src_idx_pos}];",
                            "  double sum = 0.0;",
                            "#ifdef _OPENMP",
                            "#pragma omp parallel for schedule(static) reduction(+:sum) if (r_sz >= 32768)",
                            "#endif",
                            f"  for (std::size_t i = 0; i < r_sz; ++i) sum += {src_ptr}[i];",
                            f"  value_{index}[0] = sum;",
                            "  if (!std::isfinite(sum)) return Status::nonfinite;",
                            " }",
                        ]
                    )
                    continue
                if red_axes == tuple(range(src_rank - len(red_axes), src_rank)):
                    # Trailing contiguous reduction: OpenMP over outer rows, register accumulator.
                    inner_ext = _product(src_dims[src_rank - len(red_axes) :])
                    text.extend(
                        [
                            f" if (sizes[{index}]) {{",
                            f"  const std::size_t r_inner = {inner_ext};",
                            "  if (!r_inner) {",
                            f"   std::fill_n(value_{index}, sizes[{index}], 0.0);",
                            "  } else {",
                            "   int nonfinite = 0;",
                            "#ifdef _OPENMP",
                            f"#pragma omp parallel for schedule(static) reduction(|:nonfinite) if (sizes[{src_idx_pos}] >= 32768)",
                            "#endif",
                            f"   for (std::size_t oi = 0; oi < sizes[{index}]; ++oi) {{",
                            f"    const double* row = {src_ptr} + oi * r_inner;",
                            "    double sum = 0.0;",
                            "    for (std::size_t ri = 0; ri < r_inner; ++ri) sum += row[ri];",
                            f"    value_{index}[oi] = sum;",
                            "    nonfinite |= !std::isfinite(sum) ? 1 : 0;",
                            "   }",
                            "   if (nonfinite) return Status::nonfinite;",
                            "  }",
                            " }",
                        ]
                    )
                    continue
                if red_axes == tuple(range(len(red_axes))):
                    # Leading contiguous reduction: 256-wide column-tiled accumulation.
                    outer_ext = _product(src_dims[: len(red_axes)])
                    text.extend(
                        [
                            f" if (sizes[{index}]) {{",
                            f"  const std::size_t r_outer = {outer_ext};",
                            "  if (!r_outer) {",
                            f"   std::fill_n(value_{index}, sizes[{index}], 0.0);",
                            "  } else {",
                            "   constexpr std::size_t kColTile = 256;",
                            f"   const std::size_t out_sz = sizes[{index}];",
                            "   const std::size_t col_tiles = (out_sz + kColTile - 1) / kColTile;",
                            "   int nonfinite = 0;",
                            "#ifdef _OPENMP",
                            f"#pragma omp parallel for schedule(static) reduction(|:nonfinite) if (col_tiles >= 2 && sizes[{src_idx_pos}] >= 32768)",
                            "#endif",
                            "   for (std::size_t ct = 0; ct < col_tiles; ++ct) {",
                            "    const std::size_t c0 = ct * kColTile;",
                            "    const std::size_t cn = c0 + kColTile < out_sz ? kColTile : out_sz - c0;",
                            "    double acc[kColTile];",
                            "    for (std::size_t j = 0; j < cn; ++j) acc[j] = 0.0;",
                            "    for (std::size_t ri = 0; ri < r_outer; ++ri) {",
                            f"     const double* row = {src_ptr} + ri * out_sz + c0;",
                            "     for (std::size_t j = 0; j < cn; ++j) acc[j] += row[j];",
                            "    }",
                            "    for (std::size_t j = 0; j < cn; ++j) {",
                            f"     value_{index}[c0 + j] = acc[j];",
                            "     nonfinite |= !std::isfinite(acc[j]) ? 1 : 0;",
                            "    }",
                            "   }",
                            "   if (nonfinite) return Status::nonfinite;",
                            "  }",
                            " }",
                        ]
                    )
                    continue

            # Division-free nested coordinate loops for general partial reduce
            # and multi-operand/higher-rank einsum nodes.
            # Unconditionally wrap in a block (including rank-0 scalars where
            # sizes[index] == 1) so per-node locals like `sum` never collide.
            rank = len(shape)
            text.append(f" if (sizes[{index}]) {{")
            for axis, extent in enumerate(shape):
                indent_n = "  " + " " * axis
                if axis == 0 and node.op in ("einsum", "reduce"):
                    text.append("#ifdef _OPENMP")
                    text.append(
                        f"#pragma omp parallel for schedule(static) if ({extent} >= 4 && sizes[{index}] >= 256)"
                    )
                    text.append("#endif")
                text.append(
                    f"{indent_n}for (std::size_t {coordinates[axis]} = 0; {coordinates[axis]} < {extent}; ++{coordinates[axis]}) {{"
                )
            body_indent = "  " + " " * rank
            out_pos = _address(coordinates, shape)
            if node.op == "transpose":
                operands = [f"value_{positions[source]}" for source in node.inputs]
                source_coordinates = [""] * len(shape)
                for axis, source_axis in enumerate(node.attrs["axes"]):
                    source_coordinates[source_axis] = coordinates[axis]
                expression = f"{operands[0]}[{_address(source_coordinates, node_dims[node.inputs[0]])}]"
            elif node.op == "broadcast":
                operands = [f"value_{positions[source]}" for source in node.inputs]
                source_coordinates = [coordinates[axis] for axis in node.attrs["axes"]]
                expression = f"{operands[0]}[{_address(source_coordinates, node_dims[node.inputs[0]])}]"
            else:
                operands = [f"value_{positions[source]}" for source in node.inputs]
                if node.op == "reduce":
                    labels = (tuple(range(len(node.inputs[0].spec.indices))),)
                    output_labels = tuple(
                        axis for axis in labels[0] if axis not in node.attrs["axes"]
                    )
                else:
                    labels, output_labels = node.attrs["labels"], node.attrs["output"]
                label_dimensions: dict[int, str] = {}
                for source, source_labels in zip(node.inputs, labels, strict=True):
                    for label, extent in zip(
                        source_labels, node_dims[source], strict=True
                    ):
                        if (
                            label in label_dimensions
                            and label_dimensions[label] != extent
                        ):
                            raise ValueError(
                                "host affine contraction binds one label to different runtime spaces"
                            )
                        label_dimensions[label] = extent
                label_coordinates = dict(zip(output_labels, coordinates, strict=True))
                reduced = sorted(label_dimensions.keys() - label_coordinates.keys())
                coeff_pair = (
                    (1, 1) if node.op == "reduce" else node.attrs["coefficient"]
                )
                coeff_lit = coefficient(coeff_pair)
                if reduced:
                    loop_vars = tuple(
                        f"reduction_{ordinal}" for ordinal in range(len(reduced))
                    )
                    loop_extents = tuple(label_dimensions[lbl] for lbl in reduced)
                    for lbl, lvar in zip(reduced, loop_vars, strict=True):
                        label_coordinates[lbl] = lvar
                    operand_accesses = tuple(
                        (
                            operand,
                            tuple(label_coordinates[lbl] for lbl in source_labels),
                            node_dims[source],
                        )
                        for operand, source, source_labels in zip(
                            operands, node.inputs, labels, strict=True
                        )
                    )
                    text.extend(
                        _emit_host_reduction_nest(
                            indent=body_indent,
                            loop_vars=loop_vars,
                            loop_extents=loop_extents,
                            coeff_pair=coeff_pair,
                            coeff_literal=coeff_lit,
                            operands=operand_accesses,
                            prefix=f"n{index}",
                        )
                    )
                else:
                    raw_terms = [
                        f"{operand}[{_address([label_coordinates[lbl] for lbl in source_labels], node_dims[source])}]"
                        for operand, source, source_labels in zip(
                            operands, node.inputs, labels, strict=True
                        )
                    ]
                    if not raw_terms:
                        rhs = coeff_lit
                    elif Fraction(*coeff_pair) == 1:
                        rhs = " * ".join(raw_terms)
                    else:
                        rhs = " * ".join((coeff_lit, *raw_terms))
                    text.append(f"{body_indent}double sum = 0.0;")
                    text.append(f"{body_indent}sum += {rhs};")
                expression = "sum"
            text.append(f"{body_indent}value_{index}[{out_pos}] = {expression};")
            for axis in range(rank - 1, -1, -1):
                text.append(f"{'  ' + ' ' * axis}}}")
            text.append(" }")
            text.append(
                f" if (!finite(value_{index}, sizes[{index}])) return Status::nonfinite;"
            )
        for slot_index, (_, node) in enumerate(outputs):
            text.append(
                f" if (sizes[{positions[node]}]) std::copy_n(value_{positions[node]}, sizes[{positions[node]}], outputs[{slot_index}].data);"
            )
        text.append(" return Status::success; }")
        for label, names in (
            ("inputs", [node.attrs["name"] for node in inputs]),
            ("outputs", list(program.outputs)),
        ):
            text.append(
                f"inline constexpr std::array<std::string_view, {len(names)}> {name}_{label}{{{{"
                + ", ".join('"' + item + '"' for item in names)
                + "}};"
            )
        # Preserve the original mathematical program hash as equation identity.
        metadata.append(
            f' {{"{name}", "{plan.original_logical_hash}", {name}_inputs, {name}_outputs, '
            f"workspace_{name}, work_{name}, evaluate_{name}}}"
        )
    text.append("}")
    text.append(
        emit_affine_work(
            programs,
            namespace=namespace,
            extents=extents,
            schedule=policy,
        )
    )
    text.extend(
        [
            f"namespace {namespace} {{",
            "struct Program { std::string_view name, equation; std::span<const std::string_view> inputs, outputs;",
            " bool (*workspace)(Extents, std::size_t&) noexcept; bool (*work)(Extents, std::size_t&);",
            " Status (*evaluate)(Extents, std::span<const Input>, std::span<const Output>, std::span<double>) noexcept; };",
            "inline std::span<const Program> programs() noexcept {",
            f" static const std::array<Program, {len(metadata)}> entries{{{{",
            ",\n".join(metadata),
            " }}; return entries; }",
            "inline const Program* find(std::string_view name, std::string_view equation) noexcept {",
            " for (const auto& program : programs()) if (program.name == name && program.equation == equation) return &program;",
            " return nullptr; }",
            "}",
            "",
        ]
    )
    return "\n".join(text)
