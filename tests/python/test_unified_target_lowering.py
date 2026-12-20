"""Tests for unified multi-backend target descriptors and lower_tensor_program."""

from __future__ import annotations

import shutil
from typing import TYPE_CHECKING

import pytest
from generativeqc_compiler.common.backend import (
    APPLE_M3_METAL_TARGET,
    MI300X_HIP_TARGET,
    HipTargetInfo,
    MetalTargetInfo,
)
from generativeqc_compiler.common.compiler_cache import (
    resolve_compiler_cache,
    run_cached_compiler,
)
from generativeqc_compiler.common.cpu_target import AVX2_FMA_TARGET, CpuTargetInfo
from generativeqc_compiler.common.cuda_target import CudaTargetInfo
from generativeqc_compiler.common.schedule_cache import ScheduleCache
from generativeqc_compiler.tensor import (
    Index,
    IndexSpace,
    Program,
    TensorSpec,
    add,
    exp,
    input_tensor,
    multiply,
    reduce_sum,
)
from generativeqc_compiler.tensor.runtime_aot import RuntimeShapeSpec
from generativeqc_compiler.tensor.unified_emit import lower_tensor_program

if TYPE_CHECKING:
    from pathlib import Path


def _sample_program() -> tuple[Program, RuntimeShapeSpec]:
    s = IndexSpace("n_orb", "orbital", 4)
    i = Index("i", s)
    x = input_tensor("x", TensorSpec((i,), role="input", differentiable=True))
    y = input_tensor("y", TensorSpec((i,), role="input", differentiable=True))
    z = exp(multiply(add(x, y), y))
    energy = reduce_sum(z, (0,))
    prog = Program({"energy": energy})
    spec = RuntimeShapeSpec.from_spaces(
        dimensions=("n_orb",), simple_spaces={"n_orb": "n_orb"}
    )
    return prog, spec


def _sample_cuda_target() -> CudaTargetInfo:
    return CudaTargetInfo(
        architecture="sm_89",
        compute_capability_major=8,
        compute_capability_minor=9,
        warp_size=32,
        maximum_threads_per_block=1024,
        maximum_threads_per_sm=1536,
        maximum_blocks_per_sm=24,
        registers_per_sm=65536,
        maximum_registers_per_thread=255,
        shared_memory_per_block=49152,
        shared_memory_per_block_optin=101376,
        shared_memory_per_sm=102400,
    )


def test_target_descriptors_expose_unified_target_info_and_validate() -> None:
    cpu = CpuTargetInfo(
        name="x86_64-avx2-fma",
        architecture="x86_64",
        features=("avx2", "fma"),
        vector_lanes=4,
        compiler_options=("-mavx2", "-mfma"),
        l1d_bytes=32768,
        l2_bytes=524288,
        core_count=16,
        memory_bandwidth_gb_s=120.0,
    )
    assert cpu.target_info.backend == "cpu"
    assert cpu.target_info.subgroup_size == 4
    assert cpu.target_info.maximum_resident_workgroups == 16
    assert AVX2_FMA_TARGET.target_info.backend == "cpu"

    assert MI300X_HIP_TARGET.target_info.backend == "hip"
    assert MI300X_HIP_TARGET.target_info.subgroup_size == 64
    assert APPLE_M3_METAL_TARGET.target_info.backend == "metal"
    assert APPLE_M3_METAL_TARGET.supports_native_fp64 is False

    with pytest.raises(ValueError, match="gfxXXXX"):
        HipTargetInfo(architecture="sm_90")
    with pytest.raises(ValueError, match="wavefront_size"):
        HipTargetInfo(architecture="gfx942", wavefront_size=16)
    with pytest.raises(ValueError, match="architecture"):
        MetalTargetInfo(architecture="")


def test_lower_tensor_program_across_cpu_cuda_hip_metal_with_schedule_cache(
    tmp_path: Path,
) -> None:
    prog, spec = _sample_program()
    cache = ScheduleCache(tmp_path / "unified_sched_cache")

    # 1) CPU lowering: cold miss -> store -> warm hit!
    cpu_art1 = lower_tensor_program(
        prog,
        spec,
        AVX2_FMA_TARGET,
        function_name="demo_fn",
        namespace="uni_cpu",
        schedule_cache=cache,
        shape_bucket="n=64",
        expected_replays=10,
    )
    assert cpu_art1.backend == "cpu"
    assert cpu_art1.source_language == "cpp17"
    assert cpu_art1.lowering_binding.cache_hit is False
    assert cpu_art1.fusion_plan is not None and cpu_art1.fusion_plan.absorbed_count >= 1
    assert "run_demo_fn_cpu" in cpu_art1.source

    cpu_art2 = lower_tensor_program(
        prog,
        spec,
        AVX2_FMA_TARGET,
        function_name="demo_fn",
        namespace="uni_cpu",
        schedule_cache=cache,
        shape_bucket="n=64",
        expected_replays=10,
    )
    assert cpu_art2.lowering_binding.cache_hit is True
    assert cpu_art2.identity == cpu_art1.identity

    # 2) CUDA lowering via unified entry point
    cuda_art = lower_tensor_program(
        prog,
        spec,
        _sample_cuda_target(),
        function_name="demo_fn",
        namespace="uni_cuda",
        schedule_cache=cache,
        shape_bucket="n=64",
    )
    assert cuda_art.backend == "cuda"
    assert cuda_art.source_language == "cuda_cpp17"
    assert "run_demo_fn_cuda" in cuda_art.source

    # 3) HIP lowering via unified entry point
    hip_art = lower_tensor_program(
        prog,
        spec,
        MI300X_HIP_TARGET,
        function_name="demo_fn",
        namespace="uni_hip",
        schedule_cache=cache,
        shape_bucket="n=64",
    )
    assert hip_art.backend == "hip"
    assert hip_art.source_language == "hip_stub"
    assert 'k_demo_fn_architecture[] = "gfx942"' in hip_art.source

    # 4) Metal fails closed on strict native FP64, succeeds when explicitly opting out
    with pytest.raises(ValueError, match="native IEEE-754 FP64"):
        lower_tensor_program(prog, spec, APPLE_M3_METAL_TARGET)
    metal_art = lower_tensor_program(
        prog,
        spec,
        APPLE_M3_METAL_TARGET,
        function_name="demo_fn",
        namespace="uni_metal",
        require_native_fp64=False,
    )
    assert metal_art.backend == "metal"
    assert metal_art.source_language == "metal_stub"

    # 5) Compile CPU & HIP headers with C++17!
    compiler = shutil.which("c++")
    if compiler is not None:
        (tmp_path / "uni_cpu.hpp").write_text(cpu_art1.source, encoding="utf-8")
        (tmp_path / "uni_hip.hpp").write_text(hip_art.source, encoding="utf-8")
        src = tmp_path / "check_unified.cpp"
        src.write_text(
            '#include "uni_cpu.hpp"\n#include "uni_hip.hpp"\n'
            "static_assert(uni_hip::k_demo_fn_fused_groups >= 1);\n"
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
                str(tmp_path / "u.o"),
            ],
            120.0,
            label="unified lowering cpp check",
            launcher=resolve_compiler_cache(),
        )
        assert res.returncode == 0 and not res.timed_out, res.stderr or res.stdout


def test_unified_lowering_generic_target_fp64_exec_order_strides_and_identity() -> None:
    """Verify generic TargetInfo FP64 fail-closed, execution-order arena alignment, C-order strides, and source identity."""
    from generativeqc_compiler.tensor.native_arena import plan_symbolic_arena

    # 1) Bare TargetInfo (e.g. APPLE_M3_METAL_TARGET.target_info) fails closed on strict FP64.
    prog, spec = _sample_program()
    with pytest.raises(ValueError, match="native IEEE-754 FP64"):
        lower_tensor_program(prog, spec, APPLE_M3_METAL_TARGET.target_info)
    metal_raw = lower_tensor_program(
        prog,
        spec,
        APPLE_M3_METAL_TARGET.target_info,
        require_native_fp64=False,
    )
    assert metal_raw.backend == "metal"
    assert metal_raw.source_language == "metal_stub"

    # 2) Arena planning uses dependency_order when native_execution_order == "dependencies".
    s = IndexSpace("n_orb", "orbital", 4)
    i = Index("i", s)
    x = input_tensor("x", TensorSpec((i,), role="input", differentiable=True))
    y = input_tensor("y", TensorSpec((i,), role="input", differentiable=True))
    out = add(exp(x), y)
    dep_prog = Program(
        {"out": out},
        provenance={"native_execution_order": "dependencies"},
    )
    dep_art = lower_tensor_program(
        dep_prog,
        spec,
        AVX2_FMA_TARGET,
        optimize_program=False,
        fuse_elementwise=False,
    )
    expected_arena = plan_symbolic_arena(
        dep_prog,
        dimension_symbol=spec.dimension_for_index,
        execution_nodes=dep_prog.dependency_order,
    )
    assert dep_art.arena_plan.identity == expected_arena.identity
    assert expected_arena.identity in dep_art.source

    # 3) 2D output shape (2, 3) reports dense C-order strides (3, 1), not (1, 1).
    s2 = IndexSpace("n_row", "orbital", 2)
    s3 = IndexSpace("n_col", "orbital", 3)
    r_idx, c_idx = Index("r", s2), Index("c", s3)
    a2 = input_tensor("a", TensorSpec((r_idx, c_idx), role="input"))
    b2 = input_tensor("b", TensorSpec((r_idx, c_idx), role="input"))
    prog2d = Program({"out": exp(add(a2, b2))})
    spec2d = RuntimeShapeSpec.from_spaces(
        dimensions=("n_row", "n_col"),
        simple_spaces={"n_row": "n_row", "n_col": "n_col"},
    )
    art2d = lower_tensor_program(prog2d, spec2d, AVX2_FMA_TARGET)
    assert art2d.lowering_binding.selected.request.operands[0].strides == (3, 1)
    assert art2d.lowering_binding.selected.execution.layouts[0].strides == (3, 1)

    # 4) Artifact identity reflects emitted execution contract (runtime_checks and namespace).
    base_art = lower_tensor_program(prog, spec, AVX2_FMA_TARGET, namespace="ns_a")
    ns_art = lower_tensor_program(prog, spec, AVX2_FMA_TARGET, namespace="ns_b")
    checked_spec = RuntimeShapeSpec.from_spaces(
        dimensions=("n_orb",),
        simple_spaces={"n_orb": "n_orb"},
        runtime_checks=(("n_orb > 0", "empty not allowed"),),
    )
    chk_art = lower_tensor_program(
        prog, checked_spec, AVX2_FMA_TARGET, namespace="ns_a"
    )
    assert base_art.identity != ns_art.identity
    assert base_art.identity != chk_art.identity
