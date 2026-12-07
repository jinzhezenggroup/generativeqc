# Decision: Parallelize Compensated XC Totals and Add Zero-Workspace Split-K to Tiled Vxc

Status: implemented
Date: 2026-12-07

## Problem

On high-SM, low-FP64-throughput CUDA GPUs (e.g., RTX 5090 `sm_120`, 170 SMs, `fp32_fp64_ratio == 64`, no FP64 Tensor Cores), compact-basis DFT workloads (60–256 AOs across 50k–500k grid points) exposed two SM-starvation bottlenecks in CUDA XC assembly:

1. `tiled_potential<double>` launched one CTA per upper-triangle `16x16` AO tile pair (`tile_pairs = tiles * (tiles + 1) / 2`). For `nbf = 122` (`8` tiles), only `36` CTAs (or `28` for `nbf = 108`) ran across 170 SMs, leaving ~80% of the GPU idle and consuming `387 ms` (L3) / `1,035 ms` (L5) per singlepoint on `C6H12O/rxn5941:9`.
2. `accumulate_compensated_xc_totals` was launched as `<<<1, 32>>>` (a single warp on 1 SM looping serially over all 3 channels), consuming `46 ms` (L3) / `125 ms` (L5).

## Decision

1. **Zero-workspace point-axis Split-K in `tiled_potential_body` / `generated_potential`**:
   - Added `tiled_potential_split_k(tile_pairs, count, accumulate)` which returns `split_k in [1, 32]` targeting `~384` active CTAs when `accumulate == true`, `0 < tile_pairs < 256`, and `count >= 4 * TILE` (all other cases keep `split_k == 1` and the exact non-atomic store path).
   - Each `(tile_pair, split_id, spin)` CTA reduces a disjoint contiguous `TILE`-aligned point slice `[k_begin, k_end)` and accumulates via FP64 `atomicAdd` into the canonical upper triangle `(lo <= hi)` of pre-initialized `potential` storage, followed by a single `mirror_symmetric_potential` pass so `V[i, j] == V[j, i]` bit-for-bit regardless of CTA atomic arrival order. Only `split_id == 0` performs the `point_totals` epilogue.
   - Applies to both GGA (`tiled_potential<double>`) and meta-GGA (`tiled_diagonal_potential<double>`), with zero additional device memory and no change to FP32 or large-AO paths.
2. **Channel-parallel multi-warp compensated XC total reduction**:
   - Extended `accumulate_compensated_xc_totals` to accept `gridDim.x == 3` (one CTA per channel) and one-dimensional blocks of 32–1024 threads in multiples of 32 (1–32 full warps), combining per-warp two-word `(sum, correction)` Neumaier states in shared memory before updating `totals[channel]` and `totals[channel + 3]`.
   - Updated `src/dft/cuda_xc_kernels.cuh` to launch `<<<3, 256>>>` while preserving full backward compatibility with `<<<1, 32>>>`.

## Rejected alternatives

- **Admitting `cublasDgemm` (`CudaSymmetricProduct`) for compact `Vxc` on low-FP64 GPUs**:
  Measured directly on RTX 5090 (`sm_120`, CUDA 12.9.1) on `C6H12O/rxn5941:9` ωB97X/6-31G(d) L5 DF. `cublasDgemm` dispatched `cutlass_80_tensorop_d884gemm_32x32_16x5_nt_align1` with only 16 CTAs across 170 SMs, *regressing* L5 `Vxc` from `1,035 ms` to `1,660 ms` (`+625 ms` slower) while requiring extra dense workspace. Split-K in `tiled_potential<double>` instead reduced `Vxc` to `89 ms` (L3) / `~230 ms` (L5) (`~4.4x` faster) with zero extra memory.

## Invariants

- Split-K is enabled only for FP64 `accumulate == true` launches where `potential` is pre-initialized; `accumulate == false` and large-AO bases (`tile_pairs >= 256`) retain `split_k == 1` and non-atomic stores.
- Output symmetry (`potential[row, col] == potential[col, row]`) and non-finite error auditing (`error = 3`) are preserved identically.
- `accumulate_compensated_xc_totals` preserves exact two-word Neumaier compensation within `<= 2 ULP` of `math.fsum` across tile tails, batch boundaries, and dyadic cancellation.

## Evidence

- Independent CUDA parity tests:
  - `tests/python/test_cuda_xc_compensated_totals.py`: tests both `<<<1, 32>>>` and `<<<3, 256>>>` against `math.fsum` (`<= 2 ULP`), dyadic cancellation, and non-finite auditing.
  - `tests/python/test_cuda_xc_split_k_potential.py`: verifies Python/C++ split-K schedule parity and tests `tiled_potential<double>` (`split_k = 1, 4, 14`) against NumPy FP64 `einsum` for both `spins = 1, 2` and non-tile-aligned shapes.
- Complete-endpoint RTX 5090 (`sm_120`, driver `580.95.05`, CUDA `12.9.1`) cold alternating benchmark vs `origin/master` (`a0db0526fe`) and GPU4PySCF `1.9.3` oracle verification recorded in the PR body.

## Consequences

- `Vxc` accumulation order across point-axis splits uses FP64 `atomicAdd` when `split_k > 1`. On the qualified Transition1x workloads, measured deltas vs `split_k == 1` are `dE <= 2.84e-13 Eh` and `dF <= 5.93e-11 Eh/Bohr`, staying `>100x` inside strict SCF/force accuracy tolerances; point-axis reassociation can produce larger floating-point differences on synthetic inputs with strong cancellation.
- Zero extra device memory, zero new runtime controls, and zero impact on large-AO or H100 `CudaSymmetricProduct` paths.

## Revisit when

- If a future cuBLAS release adds high-occupancy split-K FP64 GEMM kernels for small `M = N <= 256`, large `K >= 1024` on low-FP64 consumer architectures (`fp32_fp64_ratio > 2`).

## References

- `python/generativeqc_compiler/dft/xc_contraction_cuda.py`
- `python/generativeqc_compiler/dft/xc_totals_cuda.py`
- `src/dft/cuda_xc_kernels.cuh`
