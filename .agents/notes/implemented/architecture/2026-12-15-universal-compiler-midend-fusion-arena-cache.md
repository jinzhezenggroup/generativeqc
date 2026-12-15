# Decision: Universal mid-end elementwise fusion, cross-call ProgramIR static arena, and persistent ScheduleCache

Status: implemented
Date: 2026-12-15

## Problem
The GenerativeQC compiler previously had three major mid-end optimization gaps shared across all chemistry methods:

1. **Unfused elementwise chains in TensorIR AOT**: `tensor/runtime_aot.py` (used by 36 production compiler modules across CC, DF-Lambda, F12, Smooth-PNO/DLPNO, MP2, and response) emitted one memory-bound loop or CUDA kernel launch and one arena slot per elementwise node (`add`, `multiply`, `divide`, `power`, `sqrt`, `exp`, `log`, `scaled_bilinear`, `stop_gradient`). Reverse-mode VJP graphs amplify this with deep elementwise chains.
2. **Analysis-only cross-call storage planning**: `common/program_storage.py` validated physical aliases, memory effects, and same-call donations over `ProgramIR`, but stopped at lifetime analysis without computing an executable per-space aligned byte-offset Arena layout or C++17 offset table.
3. **Stateless lowering selection**: `common/lowering_selection.py:select_lowering_binding` re-evaluated and re-ranked lowering candidates on every call without a persistent, content-addressed, fail-closed schedule cache.

## Decision
Implement three clean, composable, backend-neutral mid-end passes directly in their canonical compiler layers:

1. **General elementwise fusion (`tensor/fusion.py`)**:
   - `plan_elementwise_fusion(program, execution_nodes=..., max_depth=8, max_inputs=12)` identifies single-consumer, same-shape elementwise DAGs (plus scalar/uniform constants) in exact SSA order with zero algebraic reassociation, keeping program outputs and multi-consumer intermediates materialized.
   - `tensor/native_arena.py:plan_symbolic_arena` accepts `absorbed_nodes` so absorbed intermediates receive zero arena slots while external inputs transitively keep their true live ranges.
   - All four CPU and CUDA emitters in `tensor/runtime_aot.py` (`emit_runtime_aot_cpu`, `emit_runtime_aot_cpu_split`, `emit_runtime_aot_cuda`, `emit_runtime_aot_cuda_split`) enable `fuse_elementwise=True` by default, emitting vectorizable C++ loops with post-loop fail-closed domain checks and register-resident CUDA `__global__` kernels with fail-closed `NAN` propagation. Standalone `stop_gradient` is also lowered cleanly on CPU and CUDA.
2. **Executable cross-call `ProgramIR` static Arena (`common/program_arena.py`)**:
   - `plan_program_arena(storage_plan, ...)` packs disjoint live intervals per memory space (`device:*` and `pinned` default to 256 B alignment; `pageable` / `host` default to 64 B) using deterministic coalescing, exact offset sharing for `AliasKind.VIEW`, and exact offset chaining for legal `CallDonationBinding` edges.
   - Fails closed on `blocked_spaces` (`AliasKind.UNKNOWN`) and respects `MemoryEffect.OPAQUE` lifetime pinning (`last_phase = end`).
   - `verify_program_arena` independently checks alignment, bounds, alias/donation invariants, and zero pairwise live-range byte overlap; `emit_program_arena_cpp` generates a dependency-free C++17 offset-table header.
3. **Persistent fail-closed `ScheduleCache` (`common/schedule_cache.py`)**:
   - Content-addressed by `(request, target, compilation, candidate identities, expected_replays, qualified_incumbent, shape_bucket)`.
   - Atomic `mkstemp` + `fsync` + `os.replace` writes; fail-closed on missing files, symlinks, escaping paths, oversized payloads, corrupt JSON, key mismatch, or SHA-256 tamper.
   - Integrated directly into `common/lowering_selection.py:select_lowering_binding(..., schedule_cache=..., shape_bucket=..., record_on_miss=...)`, while still enforcing all candidate legality and strict-FP64 fallback invariants on every cache hit.

## Rejected alternatives
- **Method-specific hand-fused kernels**: Would duplicate fusion logic across 36+ modules and break whenever AD/VJP graphs change.
- **Unbounded or multi-consumer recomputing fusion**: Risked register spills, exponential DAG blowup, or subtle floating-point reassociation drift. Conservative single-consumer fusion with `max_depth=8, max_inputs=12` preserves exact FP64 semantics and stays register-resident.
- **Skipping legality validation on `ScheduleCache` hits**: Rejected because a stale or tampered cache entry must never bypass strict-FP64 fallback or admission checks.

## Invariants
- Fusion never reassociates arithmetic, never absorbs program outputs or multi-consumer nodes, and preserves identical fail-closed domain errors (`divide` by zero, `sqrt(<0)`, `log(<=0)`, `power(<=0)`, `scaled_bilinear`, nonfinite outputs).
- `plan_program_arena` never packs a `blocked_space` and `verify_program_arena` guarantees zero byte overlap for overlapping live intervals.
- `ScheduleCache` never trusts disk bytes without verifying integrity hash, key digest, and live candidate legality.
- All compiler modules remain runtime/GPU-probe free (`tools/check_compiler_structure.py` passes with 0 errors).

## Evidence
- `tools/check_compiler_structure.py`: 690 compiler modules, 0 dependency errors.
- `ruff check`, `ruff format --check`, and `ty check`: 0 issues across all modified/new compiler and test files.
- Measured fusion reductions on TensorIR primal + reverse-mode VJP programs:
  - `chain_primal`: 9 absorbed ops, arena slots `9 -> 7`, CUDA kernel launches `20 -> 12` (-40%).
  - `chain_vjp`: 31 absorbed ops, arena slots `21 -> 17`, CUDA kernel launches `57 -> 26` (-54%).
  - `demo_vjp` (mixed GEMM + slice + scatter_add + nonlinear VJP): 12 absorbed ops, CUDA kernel launches `65 -> 53` (-18%).
- Compiled C++ execution (`tests/python/test_tensor_elementwise_fusion.py`): fused CPU primal + VJP matches unfused and TensorIR interpreter to `< 1e-12` at non-representative runtime shapes, shrinks runtime arena elements, and preserves fail-closed domain errors; fused CUDA compiles cleanly via `nvcc` + `sccache`.
- `tests/python/test_program_arena.py`: verifies multi-space alignment, lifetime reuse savings, `VIEW` alias offset sharing, `CallDonationBinding` reuse, `AliasKind.UNKNOWN` fail-closed rejection, `MemoryEffect.OPAQUE` pinning, and C++17 compilation of emitted offset tables.
- `tests/python/test_schedule_cache.py`: verifies miss/store/hit roundtrip, invalidation on shape bucket / replay count, fail-closed rejection of tamper / corrupt JSON / symlinks, and strict-FP64 fallback preservation.
- Existing suites (`test_tensor_runtime_aot.py`, `test_program_storage*.py`, `test_joint_lowering.py`, `test_native_lowering_selection.py`, `test_layout_transfer_binding.py`, `test_tensor_cuda_reduction_binding.py`, `test_rccsd_arena_liveness.py`, `test_codegen_profiles.py`, `test_df_cc_native_codegen.py`, `test_rccsdt_native_codegen_dependencies.py`): all pass.

## Consequences
- All 36 production `emit_runtime_aot_*` consumers automatically benefit from elementwise fusion without changing method-level code.
- Slightly larger generated C++/CUDA function bodies for fused groups, offset by significantly fewer kernel launches and smaller arenas.

## Revisit when
- Cross-shape broadcasting fusion or epilogue fusion into GEMM/contraction kernels is needed (Phase 2+ / CUTLASS epilogue lowering).
- Multi-output (sibling) elementwise fusion becomes a measurable bottleneck on GPU workloads.

## References
- `python/generativeqc_compiler/tensor/fusion.py`
- `python/generativeqc_compiler/common/program_arena.py`
- `python/generativeqc_compiler/common/schedule_cache.py`
- `python/generativeqc_compiler/tensor/runtime_aot.py`
- `python/generativeqc_compiler/common/lowering_selection.py`
