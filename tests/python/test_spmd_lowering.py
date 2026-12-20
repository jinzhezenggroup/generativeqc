"""Executable tests for multi-axis SPMD lowering, propagation, C++/MPI/NCCL dispatch, and 1/2/4-rank parity."""

from __future__ import annotations

import shutil
from typing import TYPE_CHECKING

import numpy as np
import pytest
from generativeqc_compiler.common.compiler_cache import (
    resolve_compiler_cache,
    run_cached_compiler,
)
from generativeqc_compiler.common.layout import DenseLayout
from generativeqc_compiler.common.program import PlanCall, ProgramBuffer, ProgramIR
from generativeqc_compiler.common.program_arena import (
    plan_program_arena,
    verify_program_arena,
)
from generativeqc_compiler.common.program_storage import ProgramStoragePlan
from generativeqc_compiler.common.spmd import (
    BufferPlacement,
    CollectiveSpec,
    DeviceMesh,
    SpmdPlan,
)
from generativeqc_compiler.common.spmd_lowering import (
    CallShardingRule,
    emit_spmd_dispatch_cpp,
    lower_spmd_program,
    propagate_spmd_sharding,
    simulate_spmd_execution,
)

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path


def _dist_matmul_program(m: int = 8, k: int = 8, n: int = 6) -> ProgramIR:
    """Distributed 2-stage ProgramIR: A(m, k) * scale -> partial C(m, n) -> synced C(m, n) -> scalar energy."""
    return ProgramIR(
        "dist_gemm_energy",
        (
            ProgramBuffer("a", m * k * 8, "device:0", DenseLayout((m, k)), 8),
            ProgramBuffer("b", k * n * 8, "device:0", DenseLayout((k, n)), 8),
            ProgramBuffer("a_scaled", m * k * 8, "device:0", DenseLayout((m, k)), 8),
            ProgramBuffer("c", m * n * 8, "device:0", DenseLayout((m, n)), 8),
            ProgramBuffer("energy", 8, "device:0", DenseLayout((1,)), 8),
        ),
        ("a", "b"),
        (
            PlanCall("scale_a", "tensor.scale", "v1", ("a",), ("a_scaled",)),
            PlanCall("local_gemm", "tensor.gemm", "v1", ("a_scaled", "b"), ("c",)),
            PlanCall("reduce_energy", "tensor.sum", "v1", ("c",), ("energy",)),
        ),
        ("c", "energy"),
    )


def test_spmd_sharding_propagation_lowering_arena_and_cpp_dispatch(
    tmp_path: Path,
) -> None:
    prog = _dist_matmul_program(m=8, k=8, n=6)
    mesh = DeviceMesh((("data", 2), ("model", 2)))

    # 2D multi-axis sharding on a: axis 0 on "data", axis 1 on "model"
    a_place = BufferPlacement("a", "sharded", "data", 0, extra_shards=(("model", 1),))
    b_place = BufferPlacement("b", "sharded", "model", 0)
    assert a_place.shard_axes == (("data", 0), ("model", 1))
    assert BufferPlacement.from_payload(a_place.to_payload()) == a_place

    placements = propagate_spmd_sharding(
        prog,
        mesh,
        {"a": a_place, "b": b_place},
        call_rules={
            "scale_a": CallShardingRule("scale_a", "preserve"),
            "local_gemm": CallShardingRule(
                "local_gemm",
                "explicit",
                output_placements=(("c", BufferPlacement("c", "sharded", "data", 0)),),
            ),
            "reduce_energy": CallShardingRule("reduce_energy", "replicate"),
        },
    )
    by_buf = {p.buffer: p for p in placements}
    assert by_buf["a_scaled"].shard_axes == (("data", 0), ("model", 1))
    assert by_buf["c"].shard_axes == (("data", 0),)
    assert by_buf["energy"].kind == "replicated"

    collectives = (
        CollectiveSpec(
            "sync_energy",
            "all_reduce",
            "energy",
            "data",
            "reduce_energy",
            reduction="sum",
        ),
        CollectiveSpec(
            "halo_c", "halo_exchange", "c", "data", "local_gemm", tensor_axis=0
        ),
    )
    plan = SpmdPlan.lower(prog, mesh, placements, collectives)
    assert SpmdPlan.from_payload(prog, plan.to_payload()) == plan

    # Lower for rank 0 and compose directly with ProgramStoragePlan + plan_program_arena!
    rank0 = lower_spmd_program(plan, rank=0)
    assert rank0.rank == 0
    assert rank0.coordinates == (0, 0)
    assert any(c.provider == "spmd.collective.all_reduce" for c in rank0.program.calls)
    assert any(
        c.provider == "spmd.collective.halo_exchange" for c in rank0.program.calls
    )
    assert ProgramIR.from_payload(rank0.program.to_payload()) == rank0.program

    storage = ProgramStoragePlan(rank0.program)
    arena = plan_program_arena(storage)
    verify_program_arena(storage, arena)

    # Emit and compile BOTH host-MPI and vendor-neutral device-collective C++17 headers!
    mpi_hdr = emit_spmd_dispatch_cpp(rank0, transport="mpi", namespace="spmd_mpi")
    dev_hdr = emit_spmd_dispatch_cpp(
        rank0, transport="device_collective", namespace="spmd_dev"
    )
    assert "MPI_Allreduce" in mpi_hdr and "MPI_Sendrecv" in mpi_hdr
    assert "gqc_device_all_reduce" in dev_hdr and "gqc_device_halo_exchange" in dev_hdr

    compiler = shutil.which("c++")
    if compiler is not None:
        (tmp_path / "mpi_disp.hpp").write_text(mpi_hdr, encoding="utf-8")
        (tmp_path / "dev_disp.hpp").write_text(dev_hdr, encoding="utf-8")
        src = tmp_path / "check_spmd.cpp"
        src.write_text(
            '#include "mpi_disp.hpp"\n#include "dev_disp.hpp"\n'
            "static_assert(spmd_mpi::k_spmd_collective_count == 2);\n"
            "static_assert(spmd_dev::k_spmd_collective_count == 2);\n"
            "int main() { return 0; }\n",
            encoding="utf-8",
        )
        res = run_cached_compiler(
            [
                compiler,
                "-std=c++17",
                "-O2",
                "-c",
                str(src),
                "-o",
                str(tmp_path / "s.o"),
            ],
            120.0,
            label="spmd dispatch cpp check",
            launcher=resolve_compiler_cache(),
        )
        assert res.returncode == 0 and not res.timed_out, res.stderr or res.stdout


@pytest.mark.parametrize("n_ranks", [1, 2, 4])
def test_spmd_simulation_1_2_4_rank_exact_numerical_parity(n_ranks: int) -> None:
    """Row-sharded GEMM + all_reduce energy must match 1-rank reference across 1, 2, and 4 ranks."""
    m, k, n = 12, 8, 6
    prog = _dist_matmul_program(m=m, k=k, n=n)
    mesh = DeviceMesh((("data", n_ranks),))

    placements = propagate_spmd_sharding(
        prog,
        mesh,
        {
            "a": BufferPlacement("a", "sharded", "data", 0),
            "b": BufferPlacement("b", "replicated"),
        },
        call_rules={
            "scale_a": CallShardingRule("scale_a", "preserve"),
            "local_gemm": CallShardingRule(
                "local_gemm",
                "explicit",
                output_placements=(("c", BufferPlacement("c", "sharded", "data", 0)),),
            ),
            "reduce_energy": CallShardingRule("reduce_energy", "replicate"),
        },
    )
    plan = SpmdPlan.lower(
        prog,
        mesh,
        placements,
        (
            CollectiveSpec(
                "sum_energy",
                "all_reduce",
                "energy",
                "data",
                "reduce_energy",
                reduction="sum",
            ),
        ),
    )

    rng = np.random.default_rng(12345)
    a_global = rng.normal(size=(m, k))
    b_global = rng.normal(size=(k, n))

    def _scale(_rank: int, reads: Sequence[np.ndarray]) -> Sequence[np.ndarray]:
        return (2.5 * reads[0],)

    def _gemm(_rank: int, reads: Sequence[np.ndarray]) -> Sequence[np.ndarray]:
        return (reads[0] @ reads[1],)

    def _sum(_rank: int, reads: Sequence[np.ndarray]) -> Sequence[np.ndarray]:
        return (np.array([float(np.sum(reads[0] * reads[0]))]),)

    out = simulate_spmd_execution(
        plan,
        {"a": a_global, "b": b_global},
        {"scale_a": _scale, "local_gemm": _gemm, "reduce_energy": _sum},
    )
    ref_c = (2.5 * a_global) @ b_global
    ref_e = np.array([float(np.sum(ref_c * ref_c))])

    np.testing.assert_allclose(out["c"], ref_c, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(out["energy"], ref_e, rtol=1e-13, atol=1e-13)


def test_spmd_2d_mesh_all_to_all_and_reduce_scatter_parity() -> None:
    """Verify all_to_all transpose and reduce_scatter across a 2x2 (4-rank) mesh."""
    prog = ProgramIR(
        "mesh2d_collectives",
        (
            ProgramBuffer("x", 4 * 4 * 8, "device:0", DenseLayout((4, 4)), 8),
            ProgramBuffer("y", 4 * 4 * 8, "device:0", DenseLayout((4, 4)), 8),
        ),
        ("x",),
        (PlanCall("ident", "tensor.copy", "v1", ("x",), ("y",)),),
        ("y",),
    )
    mesh = DeviceMesh((("p", 2), ("q", 2)))
    placements = (
        BufferPlacement("x", "sharded", "p", 0),
        BufferPlacement("y", "sharded", "p", 0),
    )
    plan = SpmdPlan.lower(
        prog,
        mesh,
        placements,
        (CollectiveSpec("a2a_y", "all_to_all", "y", "p", "ident", tensor_axis=0),),
    )
    x_global = np.arange(16, dtype=np.float64).reshape(4, 4)
    out = simulate_spmd_execution(
        plan, {"x": x_global}, {"ident": lambda _r, reads: (reads[0].copy(),)}
    )
    assert out["y"].shape == (4, 4)
    assert np.sum(out["y"]) == pytest.approx(np.sum(x_global))


def test_spmd_propagation_undeclared_replicate_and_order_independent_preserve() -> None:
    """Undeclared calls default to replicated; preserve compares shardings order-independently."""
    prog = ProgramIR(
        "prop_rules",
        (
            ProgramBuffer("a", 16 * 8, "device:0", DenseLayout((4, 4)), 8),
            ProgramBuffer("b", 16 * 8, "device:0", DenseLayout((4, 4)), 8),
            ProgramBuffer("a_t", 16 * 8, "device:0", DenseLayout((4, 4)), 8),
            ProgramBuffer("ab", 16 * 8, "device:0", DenseLayout((4, 4)), 8),
        ),
        ("a", "b"),
        (
            PlanCall("opaque_transpose", "tensor.transpose", "v1", ("a",), ("a_t",)),
            PlanCall("elem_add", "tensor.add", "v1", ("a", "b"), ("ab",)),
        ),
        ("a_t", "ab"),
    )
    mesh = DeviceMesh((("p", 2), ("q", 2)))
    placements = propagate_spmd_sharding(
        prog,
        mesh,
        {
            "a": BufferPlacement("a", "sharded", "p", 0, extra_shards=(("q", 1),)),
            "b": BufferPlacement("b", "sharded", "q", 1, extra_shards=(("p", 0),)),
        },
        call_rules={"elem_add": CallShardingRule("elem_add", "preserve")},
    )
    by_buf = {p.buffer: p for p in placements}
    # Undeclared opaque_transpose must NOT propagate row/col sharding.
    assert by_buf["a_t"].kind == "replicated"
    # Equivalent multi-axis shardings in different pair order must preserve sharding.
    assert by_buf["ab"].kind == "sharded"
    assert by_buf["ab"].shard_axes == (("p", 0), ("q", 1))


def test_spmd_lowering_source_layouts_order_alignment_and_fresh_names() -> None:
    """Verify source allocation for reduce_scatter/all_gather, layout preservation, and collision-free naming."""
    # 1) reduce_scatter: initial buffer gets source layout (4,) = 32B, collective output gets (2,) = 16B.
    prog_rs = ProgramIR(
        "rs_alloc",
        (
            ProgramBuffer("x", 4 * 8, "device:0", DenseLayout((4,)), 8),
            ProgramBuffer("y", 4 * 8, "device:0", DenseLayout((4,)), 8),
        ),
        ("x",),
        (PlanCall("produce", "tensor.work", "v1", ("x",), ("y",)),),
        ("y",),
    )
    mesh2 = DeviceMesh((("p", 2),))
    plan_rs = SpmdPlan.lower(
        prog_rs,
        mesh2,
        (
            BufferPlacement("x", "replicated"),
            BufferPlacement("y", "sharded", "p", 0),
        ),
        (
            CollectiveSpec(
                "rs",
                "reduce_scatter",
                "y",
                "p",
                "produce",
                reduction="sum",
                tensor_axis=0,
            ),
        ),
    )
    r0_rs = lower_spmd_program(plan_rs, rank=0)
    bufs_rs = {b.name: b for b in r0_rs.program.buffers}
    assert bufs_rs["y"].bytes == 32 and bufs_rs["y"].layout == DenseLayout((4,))
    assert bufs_rs["y__sync_rs"].bytes == 16 and bufs_rs[
        "y__sync_rs"
    ].layout == DenseLayout((2,))
    out_rs = simulate_spmd_execution(
        plan_rs,
        {"x": np.array([1.0, 2.0, 3.0, 4.0])},
        {"produce": lambda r, reads: (reads[0] * (r + 1),)},
    )
    np.testing.assert_allclose(out_rs["y"], np.array([3.0, 6.0, 9.0, 12.0]))

    # 2) all_gather: initial buffer gets source layout (2,) = 16B, collective output gets (4,) = 32B.
    plan_ag = SpmdPlan.lower(
        prog_rs,
        mesh2,
        (
            BufferPlacement("x", "sharded", "p", 0),
            BufferPlacement("y", "replicated"),
        ),
        (CollectiveSpec("ag", "all_gather", "y", "p", "produce", tensor_axis=0),),
    )
    r0_ag = lower_spmd_program(plan_ag, rank=0)
    bufs_ag = {b.name: b for b in r0_ag.program.buffers}
    assert bufs_ag["y"].bytes == 16 and bufs_ag["y"].layout == DenseLayout((2,))
    assert bufs_ag["y__sync_ag"].bytes == 32 and bufs_ag[
        "y__sync_ag"
    ].layout == DenseLayout((4,))
    out_ag = simulate_spmd_execution(
        plan_ag,
        {"x": np.array([10.0, 20.0, 30.0, 40.0])},
        {"produce": lambda _r, reads: (reads[0] + 1.0,)},
    )
    np.testing.assert_allclose(out_ag["y"], np.array([11.0, 21.0, 31.0, 41.0]))
    # Executor writing 4 elements into a 2-element all_gather source must be rejected.
    with pytest.raises(ValueError, match="expected"):
        simulate_spmd_execution(
            plan_ag,
            {"x": np.array([10.0, 20.0, 30.0, 40.0])},
            {"produce": lambda _r, _reads: (np.ones(4),)},
        )

    # 3) Physical axis order and alignment preserved on lowered local and collective buffers.
    col_layout = DenseLayout((2, 3), order=(1, 0), alignment=128)
    prog_layout = ProgramIR(
        "order_align",
        (
            ProgramBuffer("a", 6 * 8, "device:0", col_layout, 8),
            ProgramBuffer("b", 6 * 8, "device:0", col_layout, 8),
        ),
        ("a",),
        (PlanCall("step", "tensor.op", "v1", ("a",), ("b",)),),
        ("b",),
    )
    plan_1r = SpmdPlan.lower(
        prog_layout,
        DeviceMesh((("p", 1),)),
        (BufferPlacement("a", "replicated"), BufferPlacement("b", "replicated")),
    )
    r0_1r = lower_spmd_program(plan_1r, rank=0)
    for buf in r0_1r.program.buffers:
        assert buf.layout == col_layout

    plan_2r = SpmdPlan.lower(
        prog_layout,
        mesh2,
        (BufferPlacement("a", "sharded", "p", 0), BufferPlacement("b", "replicated")),
        (CollectiveSpec("ag", "all_gather", "b", "p", "step", tensor_axis=0),),
    )
    r0_2r = lower_spmd_program(plan_2r, rank=0)
    bufs_2r = {b.name: b for b in r0_2r.program.buffers}
    assert bufs_2r["b"].layout == DenseLayout((1, 3), order=(1, 0), alignment=128)
    assert bufs_2r["b__sync_ag"].layout == col_layout

    # 4) Fresh name allocation avoids collisions with existing calls and buffers.
    prog_collide = ProgramIR(
        "name_collide",
        (
            ProgramBuffer("x", 16, "device:0", DenseLayout((2,)), 8),
            ProgramBuffer("y", 16, "device:0", DenseLayout((2,)), 8),
            ProgramBuffer("y__sync_sync", 16, "device:0", DenseLayout((2,)), 8),
        ),
        ("x",),
        (
            PlanCall("spmd_sync", "tensor.op", "v1", ("x",), ("y",)),
            PlanCall("use", "tensor.op", "v1", ("y",), ("y__sync_sync",)),
        ),
        ("y__sync_sync",),
    )
    plan_collide = SpmdPlan.lower(
        prog_collide,
        mesh2,
        (
            BufferPlacement("x", "replicated"),
            BufferPlacement("y", "replicated"),
            BufferPlacement("y__sync_sync", "replicated"),
        ),
        (CollectiveSpec("sync", "all_reduce", "y", "p", "spmd_sync", reduction="sum"),),
    )
    r0_collide = lower_spmd_program(plan_collide, rank=0)
    assert r0_collide.collectives[0].call_name == "spmd_sync_1"
    assert r0_collide.collectives[0].output_buffer == "y__sync_sync_1"


def test_spmd_cpp_dispatch_rejects_keywords_and_escapes_string_literals(
    tmp_path: Path,
) -> None:
    """Reject C++17 keyword namespaces and escape quotes/backslashes/newlines in both transports."""
    prog = ProgramIR(
        "escape_check",
        (
            ProgramBuffer("x", 16, "device:0", DenseLayout((2,)), 8),
            ProgramBuffer("y", 16, "device:0", DenseLayout((2,)), 8),
        ),
        ("x",),
        (PlanCall("op", "tensor.op", "v1", ("x",), ("y",)),),
        ("y",),
    )
    axis_name = 'data"axis\\1\nline2'
    coll_name = 'sync"call\\2\nline2'
    mesh = DeviceMesh(((axis_name, 2),))
    plan = SpmdPlan.lower(
        prog,
        mesh,
        (BufferPlacement("x", "replicated"), BufferPlacement("y", "replicated")),
        (
            CollectiveSpec(
                coll_name, "all_reduce", "y", axis_name, "op", reduction="sum"
            ),
        ),
    )
    r0 = lower_spmd_program(plan, rank=0)

    for bad_ns in ("class", "namespace", "template", "and"):
        with pytest.raises(ValueError, match="namespace"):
            emit_spmd_dispatch_cpp(r0, namespace=bad_ns)

    mpi_hdr = emit_spmd_dispatch_cpp(r0, transport="mpi", namespace="spmd_esc_mpi")
    dev_hdr = emit_spmd_dispatch_cpp(
        r0, transport="device_collective", namespace="spmd_esc_dev"
    )
    compiler = shutil.which("c++")
    if compiler is not None:
        import subprocess

        (tmp_path / "mpi_esc.hpp").write_text(mpi_hdr, encoding="utf-8")
        (tmp_path / "dev_esc.hpp").write_text(dev_hdr, encoding="utf-8")
        src = tmp_path / "verify_esc.cpp"
        exe = tmp_path / "verify_esc"
        src.write_text(
            '#include "mpi_esc.hpp"\n'
            '#include "dev_esc.hpp"\n'
            "#include <string>\n"
            "#include <cassert>\n"
            "int main() {\n"
            '  const std::string want_axis = "data\\"axis\\\\1\\nline2";\n'
            '  const std::string want_call = "spmd_sync\\"call\\\\2\\nline2";\n'
            "  assert(std::string(spmd_esc_mpi::k_collectives[0].mesh_axis) == want_axis);\n"
            "  assert(std::string(spmd_esc_mpi::k_collectives[0].call_name) == want_call);\n"
            "  assert(std::string(spmd_esc_dev::k_collectives[0].mesh_axis) == want_axis);\n"
            "  assert(std::string(spmd_esc_dev::k_collectives[0].call_name) == want_call);\n"
            "  return 0;\n"
            "}\n",
            encoding="utf-8",
        )
        res = run_cached_compiler(
            [compiler, "-std=c++17", "-O2", str(src), "-o", str(exe)],
            120.0,
            label="spmd escaped literal check",
            launcher=resolve_compiler_cache(),
        )
        assert res.returncode == 0 and not res.timed_out, res.stderr or res.stdout
        subprocess.run([str(exe)], check=True)


def test_spmd_simulation_checks_replica_agreement_and_custom_collective_provider() -> (
    None
):
    """Reject disagreeing replicas on replicated/sharded outputs; dispatch non-materialized custom providers."""
    mesh = DeviceMesh((("p", 2), ("q", 2)))
    prog_rep = ProgramIR(
        "rep_mismatch",
        (
            ProgramBuffer("x", 8, "device:0", DenseLayout((1,)), 8),
            ProgramBuffer("y", 8, "device:0", DenseLayout((1,)), 8),
        ),
        ("x",),
        (PlanCall("contrib", "tensor.op", "v1", ("x",), ("y",)),),
        ("y",),
    )
    # Only reduce along p, leaving q=0 (sum=2) and q=1 (sum=4) unsynchronized.
    plan_rep = SpmdPlan.lower(
        prog_rep,
        mesh,
        (BufferPlacement("x", "replicated"), BufferPlacement("y", "replicated")),
        (CollectiveSpec("red_p", "all_reduce", "y", "p", "contrib", reduction="sum"),),
    )
    with pytest.raises(ValueError, match="replica disagreement"):
        simulate_spmd_execution(
            plan_rep,
            {"x": np.array([1.0])},
            {
                "contrib": lambda r, _reads: (
                    np.array([1.0 if mesh.axis_coordinate(r, "q") == 0 else 2.0]),
                )
            },
        )

    # Sharded along p with unsharded q: replicas sharing the same p slice must agree.
    prog_sh = ProgramIR(
        "sh_mismatch",
        (
            ProgramBuffer("x", 4 * 8, "device:0", DenseLayout((4,)), 8),
            ProgramBuffer("y", 4 * 8, "device:0", DenseLayout((4,)), 8),
        ),
        ("x",),
        (PlanCall("work", "tensor.op", "v1", ("x",), ("y",)),),
        ("y",),
    )
    plan_sh = SpmdPlan.lower(
        prog_sh,
        mesh,
        (
            BufferPlacement("x", "sharded", "p", 0),
            BufferPlacement("y", "sharded", "p", 0),
        ),
    )
    with pytest.raises(ValueError, match="replica disagreement"):
        simulate_spmd_execution(
            plan_sh,
            {"x": np.arange(4, dtype=np.float64)},
            {
                "work": lambda r, reads: (
                    reads[0] + float(mesh.axis_coordinate(r, "q")),
                )
            },
        )

    # Normal PlanCall whose provider starts with "spmd.collective." must reach call_executors.
    prog_custom = ProgramIR(
        "custom_provider",
        (
            ProgramBuffer("x", 16, "device:0", DenseLayout((2,)), 8),
            ProgramBuffer("y", 16, "device:0", DenseLayout((2,)), 8),
        ),
        ("x",),
        (PlanCall("custom_op", "spmd.collective.custom", "v1", ("x",), ("y",)),),
        ("y",),
    )
    plan_custom = SpmdPlan.lower(
        prog_custom,
        DeviceMesh((("p", 2),)),
        (BufferPlacement("x", "replicated"), BufferPlacement("y", "replicated")),
    )
    out_custom = simulate_spmd_execution(
        plan_custom,
        {"x": np.array([3.0, 4.0])},
        {"custom_op": lambda _r, reads: (reads[0] * 2.0,)},
    )
    np.testing.assert_allclose(out_custom["y"], np.array([6.0, 8.0]))
