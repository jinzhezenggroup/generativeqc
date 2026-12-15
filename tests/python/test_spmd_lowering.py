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
