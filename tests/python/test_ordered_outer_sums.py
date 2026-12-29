"""Check lowering eligibility and QC CUDA AOT extension contracts."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, TypedDict

import pytest
from generative_compiler.tensor import (
    Index,
    IndexSpace,
    Program,
    TensorSpec,
    add,
    einsum,
    input_tensor,
    transpose,
)
from generative_compiler.tensor.native_arena import plan_symbolic_arena
from generative_compiler.tensor.runtime_aot import (
    RuntimeAotFunction,
    RuntimeShapeSpec,
    _execution_nodes,
    prepare_runtime_program,
)
from generativeqc_compiler.cc.f12_runtime_aot import (
    F12RuntimeAotFunction,
    _ordered_outer_products,
    emit_f12_runtime_aot_cuda,
)

if TYPE_CHECKING:
    from generative_compiler.tensor.ir import Node


def _plan(
    *,
    expose: bool = False,
    scale: int = 1,
    weight: int = 1,
    permutation: str = "qcadb",
    alias: bool = False,
) -> dict[int, Node]:
    q = Index("q", IndexSpace("aux", "auxiliary", 5))
    orb = IndexSpace("orbitals", "orbital", 3)
    a, b, c, d = (Index(x, orb) for x in "abcd")
    x = input_tensor("x", TensorSpec((q, a, b), role="input", differentiable=True))
    y = input_tensor("y", TensorSpec((q, c, d), role="input", differentiable=True))
    source = add(x) if alias else x
    product = einsum(f"qab,qcd->{permutation}", source, y, coefficient=weight)
    first = add(product, coefficients=(scale,))
    total = einsum(f"{permutation}->cadb", add(first))
    p = Program({"r": total, **({"extra": first} if expose else {})})
    nodes = _execution_nodes(p)
    shape = RuntimeShapeSpec.from_spaces(
        dimensions=("v", "aux"), simple_spaces={"orbitals": "v", "aux": "aux"}
    )
    arena = plan_symbolic_arena(
        p, dimension_symbol=shape.dimension_for_index, execution_nodes=nodes
    )
    if alias:
        # The unfused schedule can reuse this input at the final reduction.
        slots = dict(arena.node_slots)
        slots[nodes.index(total)] = slots[nodes.index(source)]
        arena = replace(arena, node_slots=slots)
    return _ordered_outer_products(p, nodes, arena)


def test_private_leading_axis_chains_are_eligible() -> None:
    assert _plan()


class _PlanOptions(TypedDict, total=False):
    expose: bool
    scale: int
    weight: int
    permutation: str
    alias: bool


@pytest.mark.parametrize(
    "options",
    [
        {"expose": True},
        {"scale": -1},
        {"weight": 2},
        {"permutation": "cqdab"},
        {"permutation": "qdbac"},
        {"alias": True},
    ],
)
def test_unsafe_outer_chains_keep_materialization(options: _PlanOptions) -> None:
    assert not _plan(**options)


def test_emit_f12_runtime_aot_cuda_diagnostics_grid_guard_fp32_and_dgemm_hook() -> None:
    m_space = IndexSpace("rows", "orbital", 3)
    n_space = IndexSpace("cols", "orbital", 4)
    i, j = Index("i", m_space), Index("j", n_space)
    a = input_tensor("a", TensorSpec((i, j), role="input"))
    out = transpose(a, (1, 0))
    prog = prepare_runtime_program(Program({"out": out}), backend="cuda")
    shape = RuntimeShapeSpec.from_spaces(
        dimensions=("m", "n"),
        simple_spaces={"rows": "m", "cols": "n"},
    )
    header_fp64 = emit_f12_runtime_aot_cuda(
        [RuntimeAotFunction("transpose_diag", prog)],
        shape,
        namespace="test_ns",
    )
    assert "#include <string>" in header_fp64
    assert "cudaGetErrorString(status)" in header_fp64
    assert "AOT CUDA grid dimension exceeds maxGridSize.x" in header_fp64
    assert "(n - 1U) / 256U + 1U" in header_fp64
    assert "GENERATIVEQC_AOT_CUDA_DGEMM_HOOK" in header_fp64

    header_fp32 = emit_f12_runtime_aot_cuda(
        [F12RuntimeAotFunction("transpose_diag_fp32", prog)],
        shape,
        namespace="test_ns::fp32",
        scalar_type="float",
        include_header_preamble=False,
    )
    assert "#pragma once" not in header_fp32
    assert "cublasSgemm" in header_fp32
    assert "float* arena" in header_fp32
