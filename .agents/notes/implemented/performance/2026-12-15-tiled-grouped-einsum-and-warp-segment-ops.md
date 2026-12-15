# Decision: Shared-Memory Tiled CUDA `grouped_einsum`, CPU `HostGemmFn` Dispatch, and Warp/2D Segment Reductions

Status: implemented
Date: 2026-12-15

## Problem

The Phase 2 runtime-domain primitives (`grouped_einsum`, `runtime_segment_sum`, `runtime_segment_broadcast`) in `tensor/runtime_aot.py` initially emitted scalar per-thread loops on CUDA and triple-nested scalar loops on CPU:

1. On CUDA, `grouped_einsum` re-read `lhs[e, m, :]` and `rhs[e, :, n]` from global memory per output thread and suffered uncoalesced strided global reads on transposed contractions (`"mk,nk->mn"`, `"km,kn->mn"`, `"km,nk->mn"`), running at ~50% of hardware FP64 peak on RTX 5090.
2. On CPU, GEMM-shaped `grouped_einsum` bypassed `HostGemmFn` (BLAS/DGEMM) and lacked OpenMP group-level parallelism.
3. On CUDA, 1D `runtime_segment_sum` (`inner == 1`) assigned 1 thread per segment (uncoalesced and serial across long segments), and wide `runtime_segment_sum` / `runtime_segment_broadcast` mapped variable-length segments across threads in the same warp.

## Decision

1. **Shared `_GroupedGemmRecipe` matcher (`tensor/runtime_aot.py`)**:
   - Recognize all four 2D matrix-multiply orientations (`"mk,kn->mn"`, `"mk,nk->mn"`, `"km,kn->mn"`, `"km,nk->mn"` with arbitrary label names). Non-GEMM equations fall back cleanly to the general kernel/loop.
2. **CUDA 16x16 bank-conflict-free shared-memory tiled `grouped_einsum`**:
   - Launch `dim3(aot_groups, ceil(M/16), ceil(N/16))` with `dim3(16, 16, 1)` blocks (putting `aot_groups` in `grid.x` so `n_groups` scales past 65,535).
   - Use `__shared__ double As[16][17]` and `Bs[16][17]` with coalesced global loads and bank-conflict-free shared-memory transpose for `a_trans` / `b_trans`, zero-padding out-of-bounds edges for arbitrary non-tile-multiple shapes, and fail-closed `NAN` output on invalid offsets before any barrier.
3. **CPU `HostGemmFn` + optional `#ifdef _OPENMP` dispatch for `grouped_einsum`**:
   - Validate all segment offsets up front fail-closed, dispatch each active element `e in [seg_start, seg_stop)` to `HostGemmFn` (using `beta = 0.0` on `e == seg_start` and `beta = 1.0` thereafter), parallelize across groups with `#pragma omp parallel for schedule(dynamic) if(aot_groups >= 4)` under `#ifdef _OPENMP`, and audit output finiteness.
4. **Warp-cooperative 1D and 2D block-per-segment CUDA `runtime_segment_*`**:
   - When `axis == rank - 1` (statically `inner == 1`), assign one 32-thread warp per `(o, g)` segment (8 warps per 256-thread block) with coalesced stride-32 loads and `__shfl_down_sync` reduction.
   - For general `inner > 1`, dispatch a 2D block-per-segment kernel (`dim3(og, cuda_grid(inner))`) when `inner >= 64` so all threads in a block share the same `(s0, s1)` without warp divergence or `% inner` / `/ inner` divisions, keeping the 1D flat kernel for `inner < 64`.

## Rejected alternatives

- **Putting `n_groups` in `grid.z`**: Rejected because CUDA limits `gridDim.z <= 65535`, whereas scientific screened pair/group counts can exceed 65,535; placing `n_groups` in `grid.x` supports up to `2^31 - 1` groups while `M, N` tile counts in `grid.y / grid.z` stay well below 65,535.
- **Calling `cublasDgemmBatched` from host for `grouped_einsum`**: Rejected because ragged segment lengths require host-side pointer-array construction and device-to-host synchronization of runtime `offsets`, violating zero-sync device-resident AOT execution.

## Invariants

- Non-tile-multiple shapes, empty segments (`s0 == s1`), `K == 0`, and unused tail elements (`s1 < elem_dim`) produce exact zero/reference values without out-of-bounds memory access.
- Invalid offsets (`s0 < 0`, `s1 < s0`, or `s1 > elem_dim`) fail closed (throw `std::invalid_argument` on CPU; emit `NAN` tripping `audit_finite_kernel` on CUDA) without barrier divergence.

## Evidence

Measured on real **NVIDIA GeForce RTX 5090 (SM 12.0, 170 SMs)** via Slurm (`nvcc -std=c++17 -O3 -arch=sm_89`, median of 30 CUDA-event timings after 5 warmups):

- **`grouped_einsum` NT (`mk,nk->mn`, 128 groups, uneven 4–20 active elems/group, avg 12)**:
  - `32x32x32`: `0.196 ms -> 0.091 ms` (**`2.16x`** speedup, `max_diff=0.00e+00`)
  - `64x64x64`: `1.214 ms -> 0.585 ms` (**`2.08x`** speedup, `max_diff=0.00e+00`, ~`1.38 TFLOP/s` FP64 — ~85% of RTX 5090 hardware FP64 peak)
- **`grouped_einsum` NN (`mk,kn->mn`, 128 groups, avg 12 active elems/group)**:
  - `32x32x32`: `0.100 ms -> 0.091 ms` (`1.10x`, `max_diff=0.00e+00`)
  - `64x64x64`: `0.599 ms -> 0.586 ms` (`1.02x`, `max_diff=0.00e+00`, ~`1.38 TFLOP/s` FP64)
- **`runtime_segment_sum` 1D (`2048` segments x `256` elems/seg)**:
  - `0.030 ms -> 0.007 ms` (**`4.57x`** speedup, `max_diff=3.13e-13`)
- **Tests**: `pytest tests/python/test_tensor_domain_ir_and_grouped_ops.py` (5 passed on real RTX 5090) covering all 4 transposes on non-tile-multiple `19x23x17`, CPU `HostGemmFn` dispatch, warp 1D `runtime_segment_sum`, 2D block `runtime_segment_sum`/`runtime_segment_broadcast`, empty segments, tail zeroing, and fail-closed invalid offsets.

## Consequences

- `runtime_aot.py` emits two compact CUDA kernels (`1D` and `2D _blk`) for non-final-axis `runtime_segment_sum` / `runtime_segment_broadcast` so small `inner` never underutilizes warps while wide `inner >= 64` runs divergence-free.

## Revisit when

- FP32 or TF32/Tensor-Core mixed-precision `grouped_einsum` is added (where `WMMA` / `mma.sync` 16x16x16 tiles would lift throughput past scalar FP64 FMA peak).
- Extremely small per-group matrices (`M, N <= 8`) with large `n_groups` become dominant (where an 8x8 tile or warp-level tile avoids idle threads in 16x16 blocks).

## References

- `python/generativeqc_compiler/tensor/runtime_aot.py`
- `tests/python/test_tensor_domain_ir_and_grouped_ops.py`
