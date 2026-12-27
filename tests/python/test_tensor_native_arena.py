"""Shared symbolic storage legality, replay, and native ownership boundaries."""

from __future__ import annotations

import re
from dataclasses import replace
from itertools import combinations

import numpy as np
import pytest
from generativeqc_compiler.cc.native_support import (
    iteration_program,
    iteration_reuse_plan,
)
from generativeqc_compiler.common.storage import (
    BufferOp,
    BufferValue,
    MemoryEffect,
    analyze_storage,
)
from generativeqc_compiler.tensor import (
    Index,
    IndexSpace,
    Node,
    Program,
    TensorSpec,
    add,
    einsum,
    execute,
    input_tensor,
    multiply,
    native_dynamic_common,
)
from generativeqc_compiler.tensor import (
    native_dynamic as dynamic,
)
from generativeqc_compiler.tensor.iteration_reuse import analyze_iteration_reuse
from generativeqc_compiler.tensor.native_arena import (
    SymbolicArenaPlan,
    plan_symbolic_arena,
)


def _input(name: str, extent: str = "points", dtype: str = "float64") -> Node:
    spec = TensorSpec(
        (Index("i", IndexSpace(extent, "batch", 3)),), dtype=dtype, role="input"
    )
    return input_tensor(name, spec)


def _symbol(index: Index) -> str:
    return index.space.name


def _chain() -> Program:
    source = _input("source")
    first = multiply(source, source)
    second = add(first, source)
    third = multiply(second, source)
    return Program({"result": add(third, source)})


def test_reuse_agrees_with_common_storage_lifetimes() -> None:
    """Independent shared lifetime analysis checks the native coloring contract."""
    program = _chain()
    nodes = program.live_nodes
    plan = plan_symbolic_arena(program, dimension_symbol=_symbol)
    storage = analyze_storage(
        [
            BufferValue(
                node, node.spec.size * 8, "host", compiler_owned=node.op != "input"
            )
            for node in nodes
        ],
        [
            BufferOp(node, node.inputs, (node,), MemoryEffect.EXPLICIT)
            for node in nodes
            if node.op != "input"
        ],
        inputs=tuple(node for node in nodes if node.op == "input"),
        outputs=tuple(program.outputs.values()),
    )
    lifetimes = {item.owner: item for item in storage.ranges}
    assert len(plan.slots) == 2
    assert plan.sizes == ("checked_product({points})",) * 2
    for left, right in combinations(plan.node_slots, 2):
        if plan.node_slots[left] == plan.node_slots[right]:
            assert (
                lifetimes[nodes[left]].last_phase < lifetimes[nodes[right]].first_phase
            )
    for number, node in enumerate(nodes):
        for source in node.inputs:
            if source.op != "input":
                assert plan.node_slots[number] != plan.node_slots[nodes.index(source)]
    with pytest.raises(TypeError):
        plan.node_slots[1] = 100  # type: ignore[index]
    fresh = plan_symbolic_arena(_chain(), dimension_symbol=_symbol)
    assert fresh == plan and fresh.identity == plan.identity


def test_equal_representative_shapes_do_not_merge_distinct_symbols() -> None:
    rows, columns = _input("rows", "row_extent"), _input("columns", "column_extent")
    row_value, column_value = multiply(rows, rows), multiply(columns, columns)
    program = Program(
        {"rows": einsum("i->", row_value), "columns": einsum("i->", column_value)}
    )
    nodes = program.dependency_order
    plan = plan_symbolic_arena(program, dimension_symbol=_symbol, execution_nodes=nodes)
    assert row_value.spec.size == column_value.spec.size
    assert (
        plan.node_slots[nodes.index(row_value)]
        != plan.node_slots[nodes.index(column_value)]
    )
    assert (("row_extent",),) in plan.slots and (("column_extent",),) in plan.slots
    assert "1" in plan.sizes


def test_permuted_equal_symbolic_products_can_share_capacity() -> None:
    rows = Index("rows", IndexSpace("rows", "batch", 2))
    columns = Index("columns", IndexSpace("columns", "batch", 3))
    source = input_tensor("source", TensorSpec((rows, columns), role="input"))
    first = multiply(source, source)
    transposed = einsum("ij->ji", first)
    last = multiply(transposed, transposed)
    program = Program({"result": last})
    nodes = program.live_nodes
    plan = plan_symbolic_arena(program, dimension_symbol=_symbol)
    assert plan.node_slots[nodes.index(first)] == plan.node_slots[nodes.index(last)]
    assert plan.sizes == ("checked_product({columns,rows})",) * 2


def test_cross_size_candidate_uses_runtime_maximum_not_representative_extents() -> None:
    """Different runtime dimensions share only after the complete slot retires."""
    rows, columns = _input("rows", "row_extent"), _input("columns", "column_extent")
    row_value = multiply(rows, rows)
    row_sum = einsum("i->", row_value)
    column_value = einsum("i,->i", columns, row_sum)
    program = Program({"result": column_value})
    nodes = program.dependency_order
    baseline = plan_symbolic_arena(
        program, dimension_symbol=_symbol, execution_nodes=nodes
    )
    candidate = plan_symbolic_arena(
        program, dimension_symbol=_symbol, execution_nodes=nodes, cross_size_reuse=True
    )
    row_number, column_number = nodes.index(row_value), nodes.index(column_value)
    assert baseline.node_slots[row_number] != baseline.node_slots[column_number]
    assert candidate.node_slots[row_number] == candidate.node_slots[column_number]
    shared = candidate.node_slots[row_number]
    assert candidate.slots[shared] == (("column_extent",), ("row_extent",))
    assert candidate.sizes[shared] == (
        "std::max({checked_product({column_extent}),checked_product({row_extent})})"
    )
    assert candidate.identity != baseline.identity
    for row_extent, column_extent in ((1, 9), (9, 1), (3, 3), (256, 64)):
        extents = {"row_extent": row_extent, "column_extent": column_extent}

        def capacity(plan: SymbolicArenaPlan, extents: dict[str, int] = extents) -> int:
            return int(
                sum(
                    max(
                        np.prod([extents[symbol] for symbol in shape]) for shape in slot
                    )
                    for slot in plan.slots
                )
            )

        assert capacity(candidate) < capacity(baseline)
    assert candidate == plan_symbolic_arena(
        program, dimension_symbol=_symbol, execution_nodes=nodes, cross_size_reuse=True
    )


def test_cross_size_candidate_preserves_retained_cache_admission() -> None:
    """Until separately qualified, retained plans keep their exact old capacities."""
    program = _chain()
    retained = (program.live_nodes[1],)
    baseline = plan_symbolic_arena(
        program, dimension_symbol=_symbol, retained_nodes=retained
    )
    assert baseline == plan_symbolic_arena(
        program,
        dimension_symbol=_symbol,
        retained_nodes=retained,
        cross_size_reuse=True,
    )


def test_native_candidate_scope_is_nested_and_does_not_leak() -> None:
    program = iteration_program(2, 3)
    baseline = dynamic.arena_plan(program)
    with dynamic.cross_size_arena_candidate():
        candidate = dynamic.arena_plan(program)
        assert len(candidate.slots) < len(baseline.slots)
        with dynamic.cross_size_arena_candidate(False):
            assert dynamic.arena_plan(program) == baseline
        assert dynamic.arena_plan(program) == candidate
    assert dynamic.arena_plan(program) == baseline


def test_native_candidate_changes_only_storage_not_cpu_or_cuda_arithmetic() -> None:
    """Compare actual emitters, including every original CUDA kernel and launch."""
    program = iteration_program(2, 3)
    original = program.dumps()

    def emitted() -> tuple[str, str]:
        return (
            dynamic.emit_cpu_function(program, "probe", "IterationOutputs"),
            dynamic.emit_cuda_program(program, "iteration", "DeviceIterationOutputs"),
        )

    baseline = emitted()
    with dynamic.cross_size_arena_candidate():
        candidate = emitted()

    def arithmetic(source: str) -> str:
        lines = (
            line
            for line in source.splitlines()
            if not re.match(r"  double\* slot\d+=allocate", line)
        )
        return re.sub(r"slot\d+", "slot", "\n".join(lines))

    assert tuple(map(arithmetic, candidate)) == tuple(map(arithmetic, baseline))
    assert program.dumps() == original


def test_borrowed_outputs_cannot_be_overwritten_by_later_branches() -> None:
    source = _input("source")
    first = multiply(source, source)
    second = add(first, source)
    program = Program({"borrowed": first, "later": multiply(second, source)})
    nodes = program.dependency_order
    plan = plan_symbolic_arena(program, dimension_symbol=_symbol, execution_nodes=nodes)
    output_slot = plan.node_slots[nodes.index(first)]
    assert all(
        slot != output_slot
        for number, slot in plan.node_slots.items()
        if number != nodes.index(first)
    )


@pytest.mark.parametrize("changed_reference", [False, True])
def test_late_invariants_are_exclusive_across_density_replay(
    changed_reference: bool,
) -> None:
    """Execute ordinary TensorIR primitives in the actual planned numeric slots."""
    geometry, density = _input("geometry"), _input("density")
    dynamic = multiply(multiply(density, density), density)
    invariant = multiply(multiply(geometry, geometry), geometry)
    program = Program({"result": add(dynamic, invariant)})
    reuse = analyze_iteration_reuse(program, invariant_inputs=("geometry",))
    nodes = program.dependency_order
    numbers = {node: number for number, node in enumerate(nodes)}
    assert numbers[dynamic] < numbers[invariant]
    plan = plan_symbolic_arena(
        program,
        dimension_symbol=_symbol,
        execution_nodes=nodes,
        retained_nodes=reuse.invariant_nodes,
    )
    pinned = {plan.node_slots[numbers[node]] for node in reuse.invariant_nodes}
    assert len(pinned) == len(reuse.invariant_nodes)
    assert not pinned.intersection(
        plan.node_slots[numbers[node]] for node in reuse.dynamic_nodes
    )
    arenas = [np.full(3, np.nan) for _ in plan.slots]
    values = {}
    feeds = {"geometry": np.array([1.0, 2.0, 4.0]) + 3 * changed_reference}
    executed = 0

    def evaluate(node: Node) -> None:
        nonlocal executed
        arguments = tuple(
            input_tensor(f"arg_{number}", replace(source.spec, role="input"))
            for number, source in enumerate(node.inputs)
        )
        lowered = Node(node.op, arguments, node.spec, node.attributes)
        frame = {
            argument.attrs["name"]: (
                feeds[source.attrs["name"]] if source.op == "input" else values[source]
            )
            for argument, source in zip(arguments, node.inputs, strict=True)
        }
        output = execute(Program({"value": lowered}), frame).outputs["value"]
        slot = arenas[plan.node_slots[numbers[node]]]
        slot[:] = output
        values[node] = slot
        executed += 1

    for node in reuse.invariant_nodes:
        evaluate(node)
    for iteration in range(4):
        feeds["density"] = np.array([0.5, -1.0, 2.0]) + iteration
        for node in nodes:
            if node in reuse.dynamic_nodes:
                evaluate(node)
        expected = execute(program, feeds).outputs["result"]
        np.testing.assert_array_equal(values[program.outputs["result"]], expected)
    assert executed == len(reuse.invariant_nodes) + 4 * len(reuse.dynamic_nodes)


@pytest.mark.parametrize("order", ["missing", "duplicate", "reversed", "foreign"])
def test_invalid_execution_orders_fail_closed(order: str) -> None:
    program = _chain()
    nodes = program.live_nodes
    invalid = {
        "missing": nodes[:-1],
        "duplicate": (*nodes[:-1], nodes[0]),
        "reversed": tuple(reversed(nodes)),
        "foreign": (*nodes[:-1], _input("foreign")),
    }[order]
    with pytest.raises(ValueError, match="execution order"):
        plan_symbolic_arena(program, dimension_symbol=_symbol, execution_nodes=invalid)


@pytest.mark.parametrize("retained", ["input", "duplicate", "foreign"])
def test_invalid_retained_storage_fails_closed(retained: str) -> None:
    program = _chain()
    nodes = program.live_nodes
    invalid = {
        "input": (nodes[0],),
        "duplicate": (nodes[1], nodes[1]),
        "foreign": (multiply(_input("foreign"), _input("other")),),
    }[retained]
    with pytest.raises(ValueError, match="retained"):
        plan_symbolic_arena(program, dimension_symbol=_symbol, retained_nodes=invalid)


@pytest.mark.parametrize("symbol", ["", "extent+1", "a,b", 3, None])
def test_invalid_dimension_bindings_fail_closed(symbol: object) -> None:
    with pytest.raises(ValueError, match="extent identifiers"):
        plan_symbolic_arena(_chain(), dimension_symbol=lambda index: symbol)


def test_unqualified_precision_is_not_admitted() -> None:
    source = _input("source", dtype="float32")
    with pytest.raises(ValueError, match="FP64"):
        plan_symbolic_arena(
            Program({"result": multiply(source, source)}), dimension_symbol=_symbol
        )


def test_selected_order_does_not_repeat_liveness_or_dimension_binding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Supplied schedules must not pay for another full middle-end liveness pass."""
    program = _chain()
    nodes = program.dependency_order
    bound = []

    def unexpected_analysis(program: Program) -> None:
        raise AssertionError("repeated live-node analysis")

    def bind(index: Index) -> str:
        bound.append(index)
        return _symbol(index)

    monkeypatch.setattr(Program, "live_nodes", property(unexpected_analysis))
    plan = plan_symbolic_arena(program, dimension_symbol=bind, execution_nodes=nodes)
    assert len(plan.slots) == 2
    assert len(bound) == len(set(bound)) == 1


def test_native_generator_is_only_a_domain_binding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Actual native consumers must call the canonical compiler planner."""
    program = iteration_program(2, 3)
    reuse = iteration_reuse_plan(program)
    expected = plan_symbolic_arena(
        program,
        dimension_symbol=dynamic.dim_expr,
        execution_nodes=dynamic.execution_nodes(program),
        retained_nodes=reuse.invariant_nodes,
    )
    calls = []

    def planner(actual: Program, **bindings: object) -> object:
        calls.append((actual, bindings))
        return expected

    monkeypatch.setattr(native_dynamic_common, "plan_symbolic_arena", planner)
    assert dynamic.arena_plan(program, retained_nodes=reuse.invariant_nodes) is expected
    assert calls == [
        (
            program,
            {
                "dimension_symbol": dynamic.dim_expr,
                "execution_nodes": dynamic.execution_nodes(program),
                "retained_nodes": reuse.invariant_nodes,
                "cross_size_reuse": False,
            },
        )
    ]


def test_cross_size_arena_packs_high_rank_slots_together_before_low_rank() -> None:
    """Descending-rank symbolic merging avoids pairing a 4D slot with a 1D slot."""
    occ = Index("i", IndexSpace("occ", "occupied", 2))
    vir = Index("a", IndexSpace("vir", "virtual", 4))
    vir2 = Index("b", IndexSpace("vir", "virtual", 4))
    v1 = input_tensor("v1", TensorSpec((vir,), role="input"))
    t_ovv = input_tensor("t_ovv", TensorSpec((occ, vir, vir2), role="input"))
    t_vvo = input_tensor("t_vvo", TensorSpec((vir, vir2, occ), role="input"))

    # Slot 0: 1D (vir,) created first, overlaps with first 3D tensor.
    s1d_a = multiply(v1, v1)
    # Slot 1: 3D (occ, vir, vir) created second, dies before second 3D tensor.
    s3d_a = multiply(t_ovv, t_ovv)
    # Force s1d_a and s3d_a to both be live, then retire s3d_a and s1d_a.
    bridge = einsum("iab,a->i", s3d_a, s1d_a)
    # Slot 2: 3D (aux, vir, vir) created after both retired (distinct symbolic
    # shape so same-shape reuse does not already fold it).
    aux = Index("q", IndexSpace("aux", "auxiliary", 5))
    t_qvv = input_tensor("t_qvv", TensorSpec((aux, vir, vir2), role="input"))
    s3d_b = einsum("qab,i->qab", t_qvv, bridge)
    # Keep a distinct 1D output consumer so s3d_b is not an output.
    out = einsum("qab,abi->q", s3d_b, t_vvo)
    program = Program({"out": out})

    base = plan_symbolic_arena(
        program, dimension_symbol=_symbol, cross_size_reuse=False
    )
    packed = plan_symbolic_arena(
        program, dimension_symbol=_symbol, cross_size_reuse=True
    )
    # Both 3D tensors (occ, vir, vir) and (aux, vir, vir) must coalesce into a
    # single high-rank slot rather than letting s3d_b inflate the 1D slot.
    nodes = program.live_nodes
    assert (
        packed.node_slots[nodes.index(s3d_a)] == packed.node_slots[nodes.index(s3d_b)]
    )
    extents = {"occ": 20, "vir": 80, "aux": 100}

    def total_elems(plan: SymbolicArenaPlan) -> int:
        return sum(
            max(int(np.prod([extents[sym] for sym in shape] or [1])) for shape in slot)
            for slot in plan.slots
        )

    assert total_elems(packed) < total_elems(base)
    # Strict dominance: only ONE 3D-scale slot (~100*80*80 = 640_000), not two.
    assert total_elems(packed) < 700_000


def test_symbolic_arena_slot_aliases_share_slots_and_validate() -> None:
    """Verify slot_aliases unify lifetimes across in-place chains and views without overlap."""
    from generativeqc_compiler.tensor import reshape

    x = _input("x")
    y = _input("y")
    z = _input("z")
    g0 = multiply(x, y)
    g1 = multiply(x, z)
    acc = add(g0, g1)
    # View alias directly onto caller input takes zero arena slots.
    x2 = reshape(x, (Index("i2", x.spec.indices[0].space),))
    out = add(acc, x2)
    prog = Program({"out": out})
    nodes = prog.live_nodes

    aliased = plan_symbolic_arena(
        prog,
        dimension_symbol=_symbol,
        execution_nodes=nodes,
        slot_aliases={g0: acc, g1: acc, x2: x},
    )
    # g0, g1, and acc all share one physical slot; x2 has no arena slot.
    acc_slot = aliased.node_slots[nodes.index(acc)]
    assert aliased.node_slots[nodes.index(g0)] == acc_slot
    assert aliased.node_slots[nodes.index(g1)] == acc_slot
    assert nodes.index(x2) not in aliased.node_slots
    # Total slots shrinks to 2 (acc and out) instead of 4 (g0, g1, acc, x2, out).
    assert len(aliased.slots) == 2

    # Invalid aliases fail closed.
    with pytest.raises(ValueError, match="distinct owner"):
        plan_symbolic_arena(prog, dimension_symbol=_symbol, slot_aliases={acc: acc})
    with pytest.raises(ValueError, match="canonical root"):
        plan_symbolic_arena(
            prog, dimension_symbol=_symbol, slot_aliases={g0: acc, acc: out}
        )
    with pytest.raises(ValueError, match="cannot be slot aliases"):
        plan_symbolic_arena(prog, dimension_symbol=_symbol, slot_aliases={x: acc})

    # Mismatched-dtype aliases must fail closed even when owner is an input or alias is skipped.
    xf = input_tensor(
        "xf", TensorSpec((x.spec.indices[0],), role="input", dtype="float32")
    )
    xf2 = reshape(xf, (Index("i3", x.spec.indices[0].space),))
    prog_f = Program({"out": xf2})
    with pytest.raises(ValueError, match="storage"):
        plan_symbolic_arena(
            prog_f,
            dimension_symbol=_symbol,
            storage_dtype="float64",
            slot_aliases={xf2: xf},
        )
