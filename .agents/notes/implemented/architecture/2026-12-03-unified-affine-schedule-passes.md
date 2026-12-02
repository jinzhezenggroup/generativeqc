# Decision: Unify affine TensorIR lowering behind a composable middle-end pass pipeline

Status: implemented
Date: 2026-12-03

## Problem

Build-time affine TensorIR lowering in `python/generativeqc_compiler/tensor/cuda_affine.py`
and `python/generativeqc_compiler/tensor/host_affine.py` had accumulated ad-hoc,
per-feature optimization flags (`fuse_elementwise`, `fuse_contraction_epilogues`,
`tiled_matrix_products`, `reuse_intermediate_storage`, `inplace_add`,
`right_inputs`, `tiled_ao_adjoints`, etc.) with hard mutual-exclusion `ValueError`
cliffs and hardcoded resource magic numbers:

1. `reuse_intermediate_storage` was forbidden with `fuse_elementwise` (because
   liveness had been computed on raw `node.inputs` rather than post-fusion
   materialized `kernel_inputs`) and forbidden with `right_inputs` (because
   shared and lane-varying intermediates shared one flat stride).
2. `tiled_matrix_products` was forbidden with `fuse_elementwise`,
   `parallel_output_reduction`, and `right_inputs`.
3. No exact CSE pass ran on affine `Program`s before emission; only one of the
   ten production generators (`tools/generate_host_grid_maps.py`) manually called
   `rewrite(program, "exact_cse")`.
4. Shared-memory AO adjoint tile dimensions (`32/16/2/2`), shared-memory cap
   (`48 * 1024`), and register-pressure accumulator splits (`8` per loop and per
   tile group) were hardcoded inline inside the emitter rather than parameterized
   by a target-budget pass.
5. `emit_affine_host` had no CSE, elementwise fusion, or arena reuse at all, and
   several CUDA generators (`generate_ks_cpks.py`, `generate_ecp_response.py`,
   `generate_wb97mv_stationary_assembly.py`) ran with zero optimization flags.

Because these recurring scheduling patterns were not closed as composable compiler
passes, each new method/feature had to hand-pick a narrow non-conflicting flag
subset or write consumer-specific lowering patches.

## Decision

Introduce a single composable middle-end pass pipeline in
`python/generativeqc_compiler/tensor/affine_passes.py` backed by the shared
`generativeqc_compiler.common.pass_manager.PassManager` and
`generativeqc_compiler.common.storage.analyze_lifetimes`, consumed by both
`cuda_affine.py` and `host_affine.py`:

1. **`cse_and_canonicalize`**: Exact value-numbering CSE via `rewrite(program, "exact_cse")`,
   preserving `program.definitions` (AD primal validation) and FP64 summation order,
   while retaining `original_logical_hash` for mathematical equation identity (`Program.equation`).
2. **`order_and_validate`**: Affine primitive/dtype/domain admission and optional
   priority-root topological ordering (`first_outputs`).
3. **`batch_invariance`**: Multi-RHS invariance partitioning into RHS-invariant
   (`shared`) versus lane-varying (`varying`) subgraphs.
4. **`tile_and_reduction_plan`**: Shared-memory 2D matrix product tiling
   (`MatrixTileSpec`, gated by `AffineTargetConfig.max_shared_bytes`) and
   block-cooperative 1D reductions (`CooperativeReductionSpec`) on disjoint
   contraction sets, composing cleanly with multi-RHS `blockIdx.y` lane binding.
5. **`fusion_plan`**: Single-consumer elementwise and contraction-epilogue fusion
   respecting matrix-tiled, cooperative, output, and multi-RHS invariance boundaries,
   producing exact materialized `kernel_inputs`.
6. **`register_and_tile_split_plan`**: Target-budget-driven accumulator-group
   splitting (`AffineTargetConfig.effective_accumulator_limit`, bounded by both
   `max_accumulators_per_loop` and `(max_registers_per_thread - base_registers_per_thread) // registers_per_accumulator`)
   for interleaved epilogue loops and shared-memory AO adjoint tile launch groups
   (`AoAdjointTileGroup`, backed by target-parameterized `cuda_ao_adjoint_tile.py`).
7. **`arena_reuse_plan`**: Post-fusion liveness analysis via
   `common.storage.analyze_lifetimes` over materialized steps, with:
   - disjoint `shared` (`[0, shared_elements)`, stride `0`) and `varying`
     (`[shared_elements, shared_elements + lane_elements)`, stride `lane_elements`)
     partitions for multi-RHS programs (exposing both backward-compatible
     `workspace_<name>` and tighter `workspace_<name>_batch`);
   - race-free `inplace_add` donation restricted to dead same-partition,
     same-extent internal operands accessed solely elementwise at `[position]`;
   - optional cross-size symbolic slot coalescing (`std::max` capacity across
     strictly disjoint owner lifetimes, mirroring `tensor/native_arena.py`).

Expose declarative presets (`AFFINE_BASELINE_POLICY`,
`AFFINE_STANDARD_CUDA_POLICY`, `AFFINE_STANDARD_HOST_POLICY`) and migrate all 10
production affine generators (`generate_ks_cpks.py`, `generate_ecp_response.py`,
`generate_wb97mv_df_response.py`, `generate_wb97mv_fock_response.py`,
`generate_wb97mv_stationary_assembly.py`, `generate_wb97mv_grid_response.py`,
`generate_wb97mv_nuclear_grid.py`, `generate_host_grid_maps.py`,
`generate_host_ks_cpks.py`, `generate_host_nuclear_integrals.py`) onto the
unified pass pipeline while preserving full backward compatibility for existing
C++/CUDA ABIs (`launch_*`, `workspace_*`, `work_*`, `evaluate_*`, `Program.equation`).

## Rejected alternatives

- **Keep ad-hoc flags and patch individual `ValueError` checks**: Leaves scheduling
  logic entangled with C++/CUDA text generation, cannot be inspected or bisected
  with `PassManager`, and keeps `host_affine.py` isolated from CSE/fusion/arena reuse.
- **Change `Program.equation` to the post-CSE hash**: Rejected because native host
  callers (`host_ks_nuclear_response.cpp`, `host_ks_perturbation.cpp`,
  `test_host_ks_maps.py`) look up programs by the mathematical equation's original
  `logical_hash`; per `tensor/optimize.py`, the original `Program` remains the
  mathematical reference while passes optimize only its execution schedule.
- **Enable contraction-epilogue fusion in `AFFINE_STANDARD_HOST_POLICY`**: Rejected
  because fusing rank-2 binary contractions into elementwise loops would prevent
  `ordered_binary_contraction::apply` SIMD dispatch on CPU host maps. Keeping
  contractions materialized on host preserves SIMD binary contractions while
  delivering CSE, elementwise fusion, and cross-size CPU arena reuse.

## Invariants

- Every pass preserves AD primal `program.definitions` and per-intermediate
  `isfinite` checks; transactional publication after all finite checks is unchanged.
- `inplace_add` never donates an input, output, cross-partition value, or any
  operand read inside a fused `einsum`/`reduce`/`transpose`/`broadcast`.
- Cross-size symbolic coalescing merges only strictly disjoint lifetime intervals
  (`last_a < first_b or last_b < first_a`), ensuring runtime `std::max` capacity
  never exceeds the unmerged sum for any admitted shape.
- In multi-RHS programs, `shared` and `varying` arena partitions are completely
  disjoint in memory and any shared value read by a varying kernel stays live
  through the end of the launch (`shared_ready` replay safe).
- `tensor` depends only on `tensor` and `common` (`tools/check_compiler_structure.py`).

## Evidence

- Static schedule metrics across all production affine suites (legacy flags -> unified passes):
  - `ks_cpks_cuda`: kernels `74 -> 61`, arena slots `74 -> 34` (-54%), CSE `-2`, tiled matmuls `0 -> 36`, cross-size merges `8`, inplace adds `11`.
  - `ecp_layer_cuda`: kernels `18 -> 6` (-67%), arena slots `18 -> 6` (-67%).
  - `df_response_cuda`: kernels `912 -> 758` (-154 launches), arena slots `409 -> 261` (-36%), tiled matmuls `107`, cross-size merges `123`, inplace adds `151`.
  - `fock_response_cuda`: kernels `95 -> 81`, arena slots `55 -> 30` (-45%), tiled matmuls `17`, cross-size merges `15`, inplace adds `14`.
  - `grid_maps_cuda`: kernels `25 -> 20`, arena slots `25 -> 16` (-36%), CSE `-5`.
  - `nuclear_grid_cuda`: kernels `63 -> 53`, arena slots `63 -> 44` (-30%), CSE `-10`.
  - `ks_cpks_host`: loops `74 -> 61`, CPU arena slots `74 -> 34` (-54%), CSE `-2`.
- Real-GPU verification on NVIDIA GeForce RTX 5090 (`sm_120`, CUDA 12.9.1 via `srun`):
  - `cpks.physical_residual (nao=64)`: workspace `165,888 -> 89,088 B` (-46.3%), time `0.073 -> 0.051 ms` (1.42x), `max_diff = 0.000e+00`.
  - `cpks.weights (nao=64)`: workspace `269,824 -> 103,936 B` (-61.5%), time `0.097 -> 0.094 ms`, `max_diff = 0.000e+00`.
  - `fock.rks_fitted (64, 192)`: workspace `12,717,072 -> 12,681,232 B`, time `3.076 -> 3.065 ms`, `max_diff = 0.000e+00`.
  - `grid.potential (64, 4096)`: workspace `655,360 -> 360,448 B` (-45.0%), time `3.135 -> 3.127 ms`, `max_diff = 0.000e+00`.
  - `adj.feature_mixed (64, 1024, 4 RHS)`: batch workspace `16,941,056 -> 10,526,720 B` (-37.9%), `max_diff = 0.000e+00`.
- Automated tests: `tests/python/test_affine_schedule_passes.py`, `test_tensor_cuda_affine.py`,
  `test_host_affine_ordered.py`, `test_host_ks_maps.py`, `test_host_grid_maps.py`,
  `test_wb97mv_fock_lifetime.py`, `test_wb97mv_df_response_compiler.py`,
  `test_wb97mv_stationary_assembly.py`, `test_ecp_response_compiler.py`,
  `test_compiler_structure.py`, `test_source_identity_manifest.py` all pass.

## Consequences

- Adding a new affine map generator now selects a declarative `AffineSchedulePolicy`
  instead of hand-assembling mutually exclusive flags or emitter forks.
- All pass decisions are inspectable (`plan.summary()`, `plan.identity`, `plan.pass_records`)
  and individually bisectable (`disabled_passes`, `stop_after`).
- Existing callers using legacy boolean kwargs continue to work without breaking changes.

## Revisit when

- Dynamic-shape native CC emitters (`tensor/native_dynamic*.py`) and affine emitters
  can converge further onto a shared schedule contract once PR #3473/#3483 land.
- Multi-architecture backends (HIP/SYCL/Metal) need backend-specific tile geometries
  fed directly from `TargetScheduleShape` into `AffineTargetConfig`.

## References

- Issue #3472 (`arch(compiler): close the gap between IR representation, multi-arch lowering, and production reuse`)
- `python/generativeqc_compiler/tensor/affine_passes.py`
- `python/generativeqc_compiler/tensor/cuda_affine.py`
- `python/generativeqc_compiler/tensor/cuda_ao_adjoint_tile.py`
- `python/generativeqc_compiler/tensor/host_affine.py`
- `tests/python/test_affine_schedule_passes.py`
