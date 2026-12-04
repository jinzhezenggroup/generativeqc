"""CPU proofs of storage invariants and deliberately infeasible CUDA plans."""

import typing
from dataclasses import replace

import pytest
from generativeqc_compiler.common.cuda_target import cuda_target_info
from generativeqc_compiler.tensor import (
    Index,
    IndexSpace,
    Program,
    TensorSpec,
    add,
    analyze_complexity,
    broadcast,
    cast,
    einsum,
    gather,
    input_tensor,
    multiply,
    reduce_sum,
    reshape,
    runtime_indexed_select,
    transpose,
)
from generativeqc_compiler.tensor.cuda_emit import emit_cuda
from generativeqc_compiler.tensor.cuda_plan import (
    ALIGNMENT,
    Reservations,
    TensorSchedule,
    aligned,
    plan_cuda,
)
from generativeqc_compiler.tensor.cuda_reduction import (
    cooperative_reduction_provider,
    streamed_reduction_fusion_groups,
)
from generativeqc_compiler.tensor.cuda_search import estimate_schedule

TARGET = cuda_target_info("sm_80")


def vector(size: typing.Any = 65, dtype: typing.Any = "float64") -> typing.Any:
    index = Index("i", IndexSpace("axis", "batch", size))
    return input_tensor("x", TensorSpec((index,), dtype=dtype, role="input"))


def assert_disjoint_live_allocations(plan: typing.Any) -> None:
    """Independently intersect lifetimes and byte ranges for every buffer pair."""
    for i, a in enumerate(plan.steps):
        if a.virtual or not a.node.spec.size:
            continue
        assert a.offset % ALIGNMENT == 0
        assert a.offset + aligned(a.node.spec.size * 8) <= plan.arena_bytes
        for j, b in enumerate(plan.steps[i + 1 :], i + 1):
            if b.virtual or not b.node.spec.size or a.last_use < j:
                continue
            assert (
                a.offset + aligned(a.node.spec.size * 8) <= b.offset
                or b.offset + aligned(b.node.spec.size * 8) <= a.offset
            ), (i, j)


def test_default_reassociation_lowers_rank2_chain_to_two_cuda_gemms() -> None:
    ao = IndexSpace("ao", "ao", 7)
    mo = IndexSpace("mo", "orbital", 7)
    coefficients = input_tensor(
        "coefficients",
        TensorSpec((Index("mu", ao), Index("p", mo)), role="input"),
    )
    hcore = input_tensor(
        "hcore",
        TensorSpec((Index("mu", ao), Index("nu", ao)), role="input"),
    )
    program = Program(
        {"hcore_mo": einsum("mp,mn,nq->pq", coefficients, hcore, coefficients)}
    )

    optimized = plan_cuda(program, TARGET)
    preserved = plan_cuda(program, TARGET, reassociate_contractions=False)

    assert analyze_complexity(optimized.program).max_work_degree == 3
    assert analyze_complexity(preserved.program).max_work_degree == 4

    optimized_einsums = [step for step in optimized.steps if step.node.op == "einsum"]
    preserved_einsums = [step for step in preserved.steps if step.node.op == "einsum"]
    assert len(optimized_einsums) == 2
    assert all(step.gemm != "none" for step in optimized_einsums)
    assert len(preserved_einsums) == 1
    assert preserved_einsums[0].gemm == "none"

    source = emit_cuda(optimized)
    assert source.count("gemm(ctx,") == 2
    assert optimized.estimated_flops < preserved.estimated_flops


def test_reuse_keeps_inputs_and_outputs_and_releases_dead_work() -> None:
    x = vector()
    chain = [x]
    for _ in range(12):
        chain.append(add(chain[-1], x))
    plan = plan_cuda(Program({"result": chain[-1], "retained": chain[2]}), TARGET)
    assert_disjoint_live_allocations(plan)
    assert plan.arena_bytes < sum(aligned(s.node.spec.size * 8) for s in plan.steps)
    assert len({s.offset for s in plan.steps}) < len(plan.steps)
    storage = plan.storage_analysis()
    assert storage.peak_by_space["device"] <= plan.arena_bytes
    assert any(len(slot.owners) > 1 for slot in storage.slots)
    for _, i in plan.outputs:
        assert plan.steps[i].last_use == len(plan.steps)
    assert plan.peak_bytes == plan.device_bytes + plan.host_bytes


def test_opt_in_inplace_donation_reuses_final_elementwise_owner() -> None:
    x = vector()
    transient = add(x, x)
    result = multiply(transient, x)
    program = Program({"result": result})

    baseline = plan_cuda(program, TARGET)
    donated = plan_cuda(
        program,
        TARGET,
        schedule=TensorSchedule(inplace_donation=True),
    )
    transient_index = next(
        i for i, step in enumerate(donated.steps) if step.node is transient
    )
    result_index = next(
        i for i, step in enumerate(donated.steps) if step.node is result
    )
    assert donated.steps[result_index].donated_from == transient_index
    assert donated.steps[result_index].offset == donated.steps[transient_index].offset
    assert donated.arena_bytes == baseline.arena_bytes - aligned(result.spec.size * 8)
    storage = donated.storage_analysis()
    assert storage.donations == ((result_index, transient_index, result_index),)
    assert storage.slot_for(transient_index) == storage.slot_for(result_index)
    assert storage.peak_by_space["device"] == donated.arena_bytes


def test_inplace_donation_fails_closed_with_layout_optimization() -> None:
    x = vector()
    with pytest.raises(ValueError, match="not yet qualified"):
        plan_cuda(
            Program({"result": add(x, x)}),
            TARGET,
            schedule=TensorSchedule(inplace_donation=True, layouts=True),
        )


def test_alias_lifetime_follows_materialized_ancestors() -> None:
    x = vector()
    matrix = broadcast(
        x, (x.spec.indices[0], Index("j", x.spec.indices[0].space)), (0,)
    )
    view = transpose(matrix, (1, 0))
    result = add(matrix, view)
    plan = plan_cuda(
        Program({"result": result}), TARGET, schedule=TensorSchedule(views=True)
    )
    assert sum(s.virtual for s in plan.steps) == 2
    assert_disjoint_live_allocations(plan)
    assert plan.steps[0].last_use == len(plan.steps)

    i = Index("row", IndexSpace("row", "batch", 7))
    j = Index("col", IndexSpace("col", "batch", 7))
    owner = input_tensor("matrix", TensorSpec((i, j), role="input"))
    alias = transpose(owner, (1, 0))
    alias_plan = plan_cuda(
        Program({"result": add(alias, alias)}),
        TARGET,
        schedule=TensorSchedule(views=True),
    )
    owner_index = next(
        k for k, step in enumerate(alias_plan.steps) if step.node is owner
    )
    alias_index = next(
        k for k, step in enumerate(alias_plan.steps) if step.node is alias
    )
    storage = alias_plan.storage_analysis()
    owner_range = next(item for item in storage.ranges if item.owner == owner_index)
    assert alias_index in owner_range.members
    assert alias_index not in dict(storage.assignments)


def test_fusion_preserves_checks_before_subsets() -> None:
    x = vector()
    square = multiply(x, x)
    zero_axis = Index("empty", IndexSpace("empty", "batch", 0))
    empty = broadcast(square, (x.spec.indices[0], zero_axis), (0,))
    plan = plan_cuda(
        Program({"empty": empty}),
        TARGET,
        schedule=TensorSchedule(views=True, fuse=True),
    )
    assert not next(s for s in plan.steps if s.node is square).virtual


def test_streaming_reduction_virtualizes_complete_runtime_domain() -> None:
    source_axis = Index("source", IndexSpace("stream_source", "batch", 137))
    inner = Index("inner", IndexSpace("stream_inner", "batch", 127))
    domain = Index("q", IndexSpace("stream_domain", "batch", 129))
    source = input_tensor(
        "stream_source",
        TensorSpec((source_axis, inner), role="input"),
    )
    coordinates = input_tensor(
        "stream_coordinates",
        TensorSpec((domain,), dtype="int64", role="input"),
    )
    selected = runtime_indexed_select(source, ((0, coordinates),), domain)
    squared = multiply(selected, selected)
    lane = reduce_sum(squared, (1,))
    total = reduce_sum(lane, (0,))
    program = Program({"total": total})

    baseline = plan_cuda(program, TARGET)
    streamed = plan_cuda(
        program,
        TARGET,
        schedule=TensorSchedule(stream_reductions=True),
    )

    assert streamed.identity != baseline.identity
    assert streamed.arena_bytes < baseline.arena_bytes
    for node in (selected, squared):
        assert next(step for step in streamed.steps if step.node is node).virtual
    # Keep the q-only reduction frontier materialized so CUDA launches one
    # parallel lane kernel before the final scalar reduction.
    assert not next(step for step in streamed.steps if step.node is lane).virtual


def test_streamed_einsum_reduction_uses_block_parallel_reduction_axis() -> None:
    q = Index("q_cooperative", IndexSpace("stream_q_cooperative", "batch", 7))
    k = Index("k_cooperative", IndexSpace("stream_k_cooperative", "batch", 64))
    a = input_tensor("stream_a_cooperative", TensorSpec((q, k), role="input"))
    b = input_tensor("stream_b_cooperative", TensorSpec((q, k), role="input"))
    virtual_product = multiply(a, b)
    lane = einsum("qk,qk->q", virtual_product, b)
    total = reduce_sum(lane, (0,))

    plan = plan_cuda(
        Program({"total": total}),
        TARGET,
        schedule=TensorSchedule(
            stream_reductions=True,
            streamed_gemm_reduction=True,
        ),
        reassociate_contractions=False,
    )
    product_step = next(step for step in plan.steps if step.node is virtual_product)
    lane_index = next(i for i, step in enumerate(plan.steps) if step.node is lane)

    assert product_step.virtual
    assert plan.steps[lane_index].gemm == "none"
    assert cooperative_reduction_provider(plan, lane_index) == "generated"

    source = emit_cuda(plan)
    assert "for (I r = threadIdx.x; r < 64LL; r += blockDim.x)" in source
    assert "gemm(ctx," not in source


def test_streamed_reduction_fusion_groups_expose_shared_virtual_work() -> None:
    q = Index("q_shared", IndexSpace("stream_q_shared", "batch", 7))
    k = Index("k_shared", IndexSpace("stream_k_shared", "batch", 64))
    a = input_tensor("stream_a_shared", TensorSpec((q, k), role="input"))
    b = input_tensor("stream_b_shared", TensorSpec((q, k), role="input"))
    shared = multiply(a, b)
    lane_a = einsum("qk,qk->q", shared, a)
    lane_b = einsum("qk,qk->q", shared, b)
    total_a = reduce_sum(lane_a, (0,))
    total_b = reduce_sum(lane_b, (0,))

    plan = plan_cuda(
        Program({"total_a": total_a, "total_b": total_b}),
        TARGET,
        schedule=TensorSchedule(
            stream_reductions=True,
            streamed_gemm_reduction=True,
        ),
        reassociate_contractions=False,
    )
    shared_index = next(i for i, step in enumerate(plan.steps) if step.node is shared)
    lane_indices = tuple(
        sorted(
            i
            for i, step in enumerate(plan.steps)
            if step.node is lane_a or step.node is lane_b
        )
    )

    groups = streamed_reduction_fusion_groups(plan)
    assert len(groups) == 1
    group = groups[0]
    assert group.steps == lane_indices
    assert shared_index in group.shared_virtual_steps
    assert group.reduction_extent == 64
    assert group.output_shape == (7,)
    assert group.dtype == "float64"
    assert group.accumulation_dtype == "float64"

    estimates = estimate_schedule(plan)
    assert estimates["streamed_reduction_fusion_group_count"] == 1
    assert estimates["streamed_reduction_fusion_groups"] == [group.to_payload()]


def _streamed_fusion_inputs() -> tuple[typing.Any, typing.Any, typing.Any]:
    axes = (
        Index("q", IndexSpace("fusion_q", "batch", 64)),
        Index("k", IndexSpace("fusion_k", "batch", 64)),
    )
    a = input_tensor("fusion_a", TensorSpec(axes, role="input"))
    b = input_tensor("fusion_b", TensorSpec(axes, role="input"))
    return a, b, multiply(a, b)


def _streamed_fusion_plan(*lanes: typing.Any) -> typing.Any:
    return plan_cuda(
        Program({f"total_{i}": reduce_sum(lane, (0,)) for i, lane in enumerate(lanes)}),
        TARGET,
        schedule=TensorSchedule(
            stream_reductions=True,
            streamed_gemm_reduction=True,
        ),
        reassociate_contractions=False,
    )


@pytest.mark.parametrize("mapping", ["axes", "transpose", "einsum"])
def test_streamed_fusion_rejects_different_producer_coordinates(mapping: str) -> None:
    a, b, shared = _streamed_fusion_inputs()
    if mapping == "axes":
        lanes = reduce_sum(shared, (0,)), reduce_sum(shared, (1,))
    elif mapping == "transpose":
        lanes = reduce_sum(shared, (1,)), reduce_sum(transpose(shared, (1, 0)), (1,))
    else:
        lanes = einsum("qk,qk->q", shared, a), einsum("kq,kq->q", shared, b)
    plan = _streamed_fusion_plan(*lanes)
    assert next(step for step in plan.steps if step.node is shared).virtual
    assert streamed_reduction_fusion_groups(plan) == ()


@pytest.mark.parametrize("ambiguous", ["alias", "repeated_operand"])
def test_streamed_fusion_rejects_ambiguous_paths_to_one_producer(
    ambiguous: str,
) -> None:
    q = Index("q", IndexSpace("fusion_q", "batch", 7))
    inner = IndexSpace("fusion_inner", "batch", 8)
    axes = (q, Index("k", inner), Index("l", inner))
    a = input_tensor("fusion_a", TensorSpec(axes, role="input"))
    b = input_tensor("fusion_b", TensorSpec(axes, role="input"))
    shared = multiply(a, b)
    if ambiguous == "alias":
        left = reduce_sum(multiply(shared, a), (1, 2))
        right = reduce_sum(multiply(shared, transpose(shared, (0, 2, 1))), (1, 2))
    else:
        left = einsum("qkl,qlk->q", shared, a)
        right = einsum("qkl,qlk->q", shared, shared)
    plan = _streamed_fusion_plan(left, right)
    assert next(step for step in plan.steps if step.node is shared).virtual
    assert streamed_reduction_fusion_groups(plan) == ()


@pytest.mark.parametrize("transitive", [False, True])
def test_streamed_fusion_rejects_dependent_consumers(transitive: bool) -> None:
    a, _, shared = _streamed_fusion_inputs()
    left = einsum("qk,qk,q->q", shared, a, reduce_sum(a, (1,)))
    dependency = multiply(left, left) if transitive else left
    right = einsum("qk,qk,q->q", shared, a, dependency)
    plan = _streamed_fusion_plan(left, right)
    assert next(step for step in plan.steps if step.node is shared).virtual
    # Both roots have identical canonical coordinate topology; only the
    # dependency (including the materialized frontier) makes them incompatible.
    assert left.attrs["labels"] == right.attrs["labels"]
    assert left.attrs["output"] == right.attrs["output"]
    assert streamed_reduction_fusion_groups(plan) == ()


def test_streamed_fusion_proves_nested_pointwise_producers() -> None:
    a, b, shared = _streamed_fusion_inputs()
    left = reduce_sum(multiply(shared, a), (1,))
    right = reduce_sum(add(multiply(shared, b), shared), (1,))
    plan = _streamed_fusion_plan(left, right)
    shared_index = next(i for i, step in enumerate(plan.steps) if step.node is shared)
    groups = streamed_reduction_fusion_groups(plan)
    assert len(groups) == 1
    assert groups[0].shared_virtual_steps == (shared_index,)
    assert {plan.steps[i].node for i in groups[0].steps} == {left, right}
    # Diagnosing a prospective group must not change the plan or emitted source.
    identity, source = plan.identity, emit_cuda(plan)
    assert estimate_schedule(plan)["streamed_reduction_fusion_group_count"] == 1
    assert (plan.identity, emit_cuda(plan)) == (identity, source)


@pytest.mark.parametrize("view", ["cast", "reshape"])
def test_streamed_fusion_preserves_flat_access_through_views(view: str) -> None:
    a, b, shared = _streamed_fusion_inputs()
    if view == "cast":
        alias, left_operand, right_operand = (
            cast(value, "float32") for value in (shared, a, b)
        )
        axes = (1,)
    else:
        inner = IndexSpace("fusion_split_inner", "batch", 8)
        indices = (a.spec.indices[0], Index("k", inner), Index("l", inner))
        alias, left_operand, right_operand = (
            reshape(value, indices) for value in (shared, a, b)
        )
        axes = (1, 2)
    plan = _streamed_fusion_plan(
        reduce_sum(multiply(alias, left_operand), axes),
        reduce_sum(multiply(alias, right_operand), axes),
    )
    expected = tuple(
        i
        for i, step in enumerate(plan.steps)
        if step.node is shared or step.node is alias
    )
    assert len(expected) == 2
    assert all(plan.steps[i].virtual for i in expected)
    groups = streamed_reduction_fusion_groups(plan)
    assert len(groups) == 1
    assert groups[0].shared_virtual_steps == expected


def test_streamed_fusion_keeps_unproved_alias_ancestors_opaque() -> None:
    a, b, shared = _streamed_fusion_inputs()
    alias = transpose(shared, (1, 0))
    plan = _streamed_fusion_plan(
        reduce_sum(multiply(alias, transpose(a, (1, 0))), (1,)),
        reduce_sum(multiply(alias, transpose(b, (1, 0))), (1,)),
    )
    alias_index = next(i for i, step in enumerate(plan.steps) if step.node is alias)
    shared_index = next(i for i, step in enumerate(plan.steps) if step.node is shared)
    groups = streamed_reduction_fusion_groups(plan)
    assert len(groups) == 1
    assert groups[0].shared_virtual_steps == (alias_index,)
    assert shared_index not in groups[0].shared_virtual_steps


def test_streaming_reduction_stops_before_partial_source_consumption() -> None:
    x = vector(16)
    squared = multiply(x, x)
    subset = gather(squared, 0, (0, 3, 7))
    total = reduce_sum(subset, (0,))
    plan = plan_cuda(
        Program({"total": total}),
        TARGET,
        schedule=TensorSchedule(stream_reductions=True),
    )

    # The q-only frontier remains materialized, and the partial gather blocks
    # streaming of its source so arithmetic/bounds diagnostics are still
    # evaluated over the complete original domain.
    assert not next(step for step in plan.steps if step.node is subset).virtual
    assert not next(step for step in plan.steps if step.node is squared).virtual


def test_streaming_reduction_stops_when_einsum_sibling_domain_is_empty() -> None:
    q = Index("q_zero", IndexSpace("stream_q_zero", "batch", 8))
    k = Index("k_zero", IndexSpace("stream_k_zero", "batch", 0))
    x = input_tensor("stream_x_zero", TensorSpec((q,), role="input"))
    empty = input_tensor("stream_empty", TensorSpec((k,), role="input"))
    squared = multiply(x, x)
    contraction = einsum("q,k->q", squared, empty)
    total = reduce_sum(contraction, (0,))
    plan = plan_cuda(
        Program({"total": total}),
        TARGET,
        schedule=TensorSchedule(stream_reductions=True),
    )

    assert not next(step for step in plan.steps if step.node is squared).virtual


def test_constrained_plan_shrinks_panels_and_rejects_below_indivisible_minimum() -> (
    None
):
    i = Index("i", IndexSpace("rows", "batch", 17))
    j = Index("j", IndexSpace("cols", "batch", 19))
    k = Index("k", IndexSpace("inner", "batch", 23))
    a = input_tensor("a", TensorSpec((i, k), role="input"))
    b = input_tensor("b", TensorSpec((k, j), role="input"))
    program = Program({"c": einsum("ik,kj->ji", a, b)})
    schedule = TensorSchedule(direct_gemm=False)
    full = plan_cuda(program, TARGET, schedule=schedule, library_bytes=0)
    budget = full.peak_bytes - full.panel_bytes + ALIGNMENT
    tiny = plan_cuda(
        program, TARGET, schedule=schedule, library_bytes=0, max_bytes=budget
    )
    assert tiny.panel_bytes == ALIGNMENT
    assert tiny.schedule.tile_m < schedule.tile_m
    assert tiny.peak_bytes <= budget
    assert_disjoint_live_allocations(tiny)
    with pytest.raises(ValueError, match="infeasible"):
        plan_cuda(
            program, TARGET, schedule=schedule, library_bytes=0, max_bytes=budget - 1
        )


def test_reservations_are_real_capacities_and_change_identity() -> None:
    program = Program({"x": vector()})
    plain = plan_cuda(program, TARGET)
    reserved = plan_cuda(
        program,
        TARGET,
        reservations=Reservations(t=3, r=500, diis=4096, concurrent=10000),
    )
    assert reserved.device_bytes - plain.device_bytes == aligned(14599)
    assert reserved.identity != plain.identity
    with pytest.raises(ValueError, match="infeasible"):
        plan_cuda(
            program,
            TARGET,
            max_bytes=plain.peak_bytes,
            reservations=reserved.reservations,
        )


def test_recomputation_can_reduce_retention_with_more_work() -> None:
    x = vector(8192)
    # Breadth/depth scheduling otherwise keeps all these large independent
    # intermediates until their scalar root reductions have executed.
    roots = {
        f"r{i}": reduce_sum(add(x, x, coefficients=(1, i + 1)), (0,)) for i in range(6)
    }
    program = Program(roots)
    retained = plan_cuda(program, TARGET)
    recomputed = plan_cuda(program, TARGET, schedule=TensorSchedule(recompute=True))
    assert recomputed.arena_bytes < retained.arena_bytes
    assert_disjoint_live_allocations(recomputed)
    shared = multiply(x, x)
    program = Program(
        {"a": reduce_sum(shared, (0,)), "b": reduce_sum(add(shared, x), (0,))}
    )
    retained = plan_cuda(program, TARGET)
    recomputed = plan_cuda(program, TARGET, schedule=TensorSchedule(recompute=True))
    assert sum(s.node is shared for s in recomputed.steps) == 2
    assert recomputed.estimated_flops > retained.estimated_flops


@pytest.mark.parametrize(
    "equation,expected",
    [
        ("ik,kj->ij", "NN"),
        ("ki,kj->ij", "TN"),
        ("ik,jk->ij", "NT"),
        ("ki,jk->ij", "TT"),
        ("bik,bkj->bij", "NN"),
    ],
)
def test_direct_gemm_flags(equation: typing.Any, expected: typing.Any) -> None:
    from test_tensor_cuda_gemm import node_for

    plan = plan_cuda(
        Program({"c": node_for(equation, {"i": 3, "j": 5, "k": 7, "b": 2})}), TARGET
    )
    assert plan.steps[-1].gemm == "direct-" + expected
    assert plan.panel_bytes == 0


def test_invalid_types_overflow_and_float32_admission() -> None:
    fp32 = plan_cuda(Program({"x": vector(dtype="float32")}), TARGET)
    assert fp32.precision == "fp32"
    for value in (True, -1, 2**63):
        with pytest.raises(ValueError):
            Reservations(t=value)
        with pytest.raises(ValueError):
            TensorSchedule(tile_m=value)
    with pytest.raises(ValueError, match="signed-64-bit"):
        plan_cuda(Program({"x": vector(2**59)}), TARGET, max_bytes=2**63 - 1)
    with pytest.raises(ValueError, match="workgroup"):
        plan_cuda(
            Program({"x": vector()}),
            TARGET,
            schedule=replace(TensorSchedule(), threads=2048),
        )


def test_cublas_retained_storage_cannot_be_hidden_by_zero_user_workspace() -> None:
    from test_tensor_cuda_gemm import node_for

    program = Program({"c": node_for("ik,kj->ij", {"i": 3, "j": 5, "k": 7})})
    plan = plan_cuda(program, TARGET, library_bytes=0)
    assert plan.provider_bytes == 96 * 1024**2
    assert plan.device_bytes == plan.allocation_bytes + plan.provider_bytes
    with pytest.raises(ValueError, match="provider allowance"):
        plan_cuda(program, TARGET, library_bytes=0, provider_bytes=0)
    with pytest.raises(ValueError, match="infeasible"):
        plan_cuda(program, TARGET, library_bytes=0, max_bytes=plan.peak_bytes - 1)
    # Empty contractions never create a provider handle or charge an allowance.
    empty = Program({"c": node_for("ik,kj->ij", {"i": 3, "j": 5, "k": 0})})
    assert plan_cuda(empty, TARGET).provider_bytes == 0


@pytest.mark.parametrize(
    "equation,expected,expected_dims",
    [
        ("ki,jk->ji", "swap-NN", (5, 3, 7, 1)),
        ("ik,jk->ji", "swap-NT", (5, 3, 7, 1)),
        ("ki,kj->ji", "swap-TN", (5, 3, 7, 1)),
        ("ik,kj->ji", "swap-TT", (5, 3, 7, 1)),
        ("bki,bkj->bji", "swap-TN", (5, 3, 7, 2)),
        ("abef,ijef->ijab", "swap-NT", (15, 6, 6, 1)),
    ],
)
def test_swapped_output_contractions_lower_to_direct_swap_gemm(
    equation: typing.Any, expected: typing.Any, expected_dims: tuple[int, int, int, int]
) -> None:
    from test_tensor_cuda_gemm import node_for

    dims = {"i": 3, "j": 5, "k": 7, "b": 2, "a": 3, "e": 3, "f": 2}
    plan = plan_cuda(Program({"c": node_for(equation, dims)}), TARGET)
    assert plan.steps[-1].gemm == "direct-" + expected
    assert plan.panel_bytes == 0
    source = emit_cuda(plan)
    m, n, k, batch = expected_dims
    ta, tb = expected[-2:]
    assert f"gemm(ctx, '{ta}', '{tb}', {m}, {n}, {k}," in source
    assert f", {batch}, " in source


def test_views_schedule_preserves_direct_gemm_operands_and_fuses_bijective_views() -> (
    None
):
    from generativeqc.experimental import array_api as xp
    from generativeqc_compiler.tensor import slice_tensor

    # Slice operands feeding a direct batched GEMM must stay materialized under
    # views=True so the contraction stays direct-NN instead of demoting to packed,
    # while bijective reshape + single-occurrence concat fuses elementwise work.
    def single_join_fn(x: typing.Any, w: typing.Any, other: typing.Any) -> typing.Any:
        prod = xp.matmul(x[:, :, :6], w[:, :6, :6])
        sq = prod * prod
        flat = xp.reshape(sq, (4, 48))
        return xp.concat((flat, other), axis=1)

    def repeated_join_fn(x: typing.Any, w: typing.Any) -> typing.Any:
        prod = xp.matmul(x[:, :, :6], w[:, :6, :6])
        sq = prod * prod
        flat = xp.reshape(sq, (4, 48))
        return xp.concat((flat, flat), axis=1)

    x_in = xp.zeros((4, 8, 12))
    w_in = xp.zeros((4, 12, 12))
    other_in = xp.zeros((4, 48))

    single_prog = xp.compile(single_join_fn).lower(x_in, w_in, other_in)
    plan = plan_cuda(
        single_prog,
        TARGET,
        schedule=TensorSchedule(views=True, fuse=True),
    )
    prod_step = next(s for s in plan.steps if s.node.op == "einsum")
    sq_step = next(s for s in plan.steps if s.node.op == "multiply")
    gemm_operand_reshape = next(
        s
        for s in plan.steps
        if s.node.op == "reshape" and s.node.spec.shape == (4, 8, 6)
    )
    flat_step = next(
        s for s in plan.steps if s.node.op == "reshape" and s.node.spec.shape == (4, 48)
    )
    assert prod_step.gemm == "direct-NN"
    assert not gemm_operand_reshape.virtual
    assert plan.panel_bytes == 0
    assert sq_step.virtual
    assert flat_step.virtual
    assert emit_cuda(plan)

    # Repeated concat input must not duplicate arithmetic work by fusing sq.
    dup_prog = xp.compile(repeated_join_fn).lower(x_in, w_in)
    dup_plan = plan_cuda(
        dup_prog,
        TARGET,
        schedule=TensorSchedule(views=True, fuse=True),
    )
    assert not next(s for s in dup_plan.steps if s.node.op == "multiply").virtual

    # Elementwise -> virtual reshape -> slice must NOT fuse past slice, because
    # slicing away an overflow/zero divisor would alter error semantics.
    s_in = vector(16)
    s_sq = multiply(s_in, s_in)
    s_2d = reshape(
        s_sq,
        (
            Index("r4", IndexSpace("r4", "batch", 4)),
            Index("c4", IndexSpace("c4", "batch", 4)),
        ),
    )
    s_cut = slice_tensor(s_2d, ((0, 2), (0, 4)))
    cut_plan = plan_cuda(
        Program({"out": s_cut}),
        TARGET,
        schedule=TensorSchedule(views=True, fuse=True),
    )
    assert not next(s for s in cut_plan.steps if s.node is s_sq).virtual

    # Repeated elementwise operand through a virtual reshape must NOT fuse sq,
    # because evaluating sq through both operands of multiply(flat, flat) would
    # duplicate arithmetic work.
    dup_ew_out = multiply(s_2d, s_2d)
    dup_ew_plan = plan_cuda(
        Program({"out": dup_ew_out}),
        TARGET,
        schedule=TensorSchedule(views=True, fuse=True),
    )
    assert not next(s for s in dup_ew_plan.steps if s.node is s_sq).virtual

    # Oversized broadcast views feeding a direct-eligible GEMM must stay virtual
    # when materializing them would exceed max_bytes, allowing bounded packed
    # panels to admit the plan instead of failing the fixed-budget check.
    from generativeqc_compiler.tensor import broadcast

    bi = Index("bi", IndexSpace("bi", "batch", 2))
    bk = Index("bk", IndexSpace("bk", "batch", 10_000_000))
    bj = Index("bj", IndexSpace("bj", "batch", 2))
    sa = input_tensor("sa", TensorSpec((), role="input"))
    sb = input_tensor("sb", TensorSpec((), role="input"))
    ba = broadcast(sa, (bi, bk), ())
    bb = broadcast(sb, (bk, bj), ())
    big_plan = plan_cuda(
        Program({"out": einsum("ik,kj->ij", ba, bb)}),
        TARGET,
        schedule=TensorSchedule(views=True, direct_gemm=True),
    )
    assert next(s for s in big_plan.steps if s.node is ba).virtual
    assert next(s for s in big_plan.steps if s.node is bb).virtual
    assert big_plan.steps[-1].gemm == "packed"
    assert big_plan.peak_bytes <= big_plan.max_bytes
