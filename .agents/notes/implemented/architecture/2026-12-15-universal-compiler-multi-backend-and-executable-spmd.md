# Decision: Unified multi-backend target lowering and executable first-class ProgramIR SPMD

Status: implemented
Date: 2026-12-15

## Problem
The compiler previously had fragmented target descriptors (`CpuTargetInfo` lacked `.target_info` and hardware capacity fields; HIP and Metal had no typed target descriptors), no single target-parameterized lowering entry point tying together optimization, fusion, arena planning, and persistent schedule caching, and `common/spmd.py` stopped at single-axis metadata without executable per-rank `ProgramIR` lowering, automatic sharding propagation, `all_to_all`/`halo_exchange` collectives, or C++/MPI/NCCL dispatch emission.

## Decision
Implement unified multi-backend target lowering and executable SPMD in their canonical compiler layers:

1. **Unified target descriptors (`common/backend.py`, `common/cpu_target.py`, `common/cuda_target.py`)**:
   - Add validated `HipTargetInfo` (CDNA/RDNA `gfxXXXX`, wavefront 32/64, LDS, CU count, FP64 matrix cores) and `MetalTargetInfo` (Apple Silicon SIMD width, explicit `supports_native_fp64=False` fail-closed contract) with canonical catalog entries (`MI250X_HIP_TARGET`, `MI300X_HIP_TARGET`, `APPLE_M3_METAL_TARGET`, `APPLE_M4_METAL_TARGET`).
   - Add `.target_info` and optional cache/core/bandwidth fields to `CpuTargetInfo` (preserving schema-v1 `to_payload()`), and optional `fp64_tensor_cores`, `interconnect`, and `memory_bandwidth_gb_s` fields to `CudaTargetInfo`.
2. **Target-parameterized TensorIR lowering entry point (`tensor/unified_emit.py`)**:
   - `lower_tensor_program(...)` connects target resolution -> `prepare_runtime_program` -> `plan_elementwise_fusion` -> `plan_symbolic_arena` -> `select_lowering_binding(..., schedule_cache=...)` -> target emitter (`emit_runtime_aot_cpu`, `emit_runtime_aot_cuda`, or HIP/Metal lowering artifact descriptors), failing closed when `require_native_fp64=True` targets a backend without hardware FP64 (e.g., Apple Metal).
3. **Executable multi-axis `ProgramIR` SPMD (`common/spmd.py` + `common/spmd_lowering.py`)**:
   - Extend `BufferPlacement` with optional `extra_shards` for 2D/ND sharding (preserving exact schema-v1 payload when single-axis) and add `all_to_all` and `halo_exchange` to `COLLECTIVE_KINDS`.
   - Add `propagate_spmd_sharding` (forward sharding propagation with conservative `replicated` fallback), `lower_spmd_program` (emits SSA-valid per-rank `ProgramIR` with local shard capacities and explicit `spmd.collective.*` `PlanCall`s composable with `ProgramStoragePlan` and `plan_program_arena`), `emit_spmd_dispatch_cpp` (dependency-free C++17 MPI and NCCL dispatch headers), and `simulate_spmd_execution` (multi-rank parity simulator).

## Rejected alternatives
- **Silently downcasting FP64 to FP32 on Apple Metal**: Violates scientific correctness; `MetalTargetInfo.supports_native_fp64=False` fails closed unless the caller explicitly opts out.
- **Lowering collectives outside `ProgramIR`**: Would prevent `ProgramStoragePlan` and `plan_program_arena` from tracking communication buffer lifetimes and scratch capacity uniformly.

## Invariants
- Existing single-axis `SpmdPlan` and `BufferPlacement` schema-v1 payloads and identities remain byte-identical.
- Lowered per-rank `ProgramIR`s satisfy all SSA invariants and compose directly with `ProgramStoragePlan` and `plan_program_arena`.
- Compiler modules remain runtime/MPI/NCCL/GPU-probe free (`tools/check_compiler_structure.py` = 0 errors).

## Evidence
- `tools/check_compiler_structure.py`: 692 compiler modules, 0 dependency errors.
- `ruff check`, `ruff format --check`, `ty check`: 0 errors.
- `tests/python/test_unified_target_lowering.py`: verifies CPU, CUDA, HIP, and Metal target descriptors, end-to-end `ScheduleCache` miss->store->hit through `lower_tensor_program`, Metal fail-closed native FP64 rejection, and C++17 compilation of CPU + HIP artifacts.
- `tests/python/test_spmd_lowering.py` + `tests/python/test_program_spmd.py`: 22 passed, including 2D multi-axis sharding propagation, `lower_spmd_program` -> `plan_program_arena` + `verify_program_arena`, C++17 compilation of MPI and NCCL dispatch headers, and 1-rank vs 2-rank vs 4-rank exact numerical parity (`< 1e-13`).

## Consequences
- Adding a new chemistry method in TensorIR or `ProgramIR` automatically inherits multi-backend target lowering, persistent schedule caching, and multi-rank SPMD lowering without per-method boilerplate.

## Revisit when
- Native HIP/ROCm or Metal code emitters (`emit_runtime_aot_hip`, `emit_runtime_aot_metal`) replace the portable GPU artifact stubs.

## References
- `python/generativeqc_compiler/common/backend.py`
- `python/generativeqc_compiler/common/cpu_target.py`
- `python/generativeqc_compiler/common/cuda_target.py`
- `python/generativeqc_compiler/common/spmd.py`
- `python/generativeqc_compiler/common/spmd_lowering.py`
- `python/generativeqc_compiler/tensor/unified_emit.py`
