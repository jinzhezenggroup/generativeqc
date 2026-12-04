# Decision: Strict-FP64 Rys-Quadrature Direct Through-f Value & Derivative Engine and SM120 1e Derivative Fix for OMol25

Status: implemented
Date: 2026-12-04

## Problem

Complete-endpoint Direct `WB97M-V/RKS` (`def2-TZVPD`, spherical, through-`f`, unpruned `48x16x32` grid, strict FP64) on RTX 5090 (`sm_120`) suffered from three severe defects on `origin/master` (`587886656`):

1. **Severe Direct through-`f` J/K/LR-K and derivative throughput deficit**: On 12-atom water (`232` spherical AOs), clean `origin/master` took `196.39 s` cold (`34` Fock builds, ~`5 s`/Fock) because through-`f` (`L_max == 3`) range-separated exchange and derivative paths fell back to unspecialized bounded quartet kernels with deep `-rdc=true` device call frames and global `atomicAdd` cursor contention.
2. **Broken `sm_120` one-electron nuclear-attraction forces**: On NVCC 12.9.86 targeting `-arch=sm_120`, `cicc` miscompiled `eval_v_grad_x_pair` when both `fill_hermite_row` and `fill_coulomb_r0_tet` were `__forceinline__`, producing `0.191 Eh/Bohr` finite-difference error on `H2O/sto-3g/RHF` and `1.141 Eh/Bohr` force error on 12-atom `WB97M-V/def2-TZVPD` against GPU4PySCF 1.8.1.
3. **Edge-case guard in stationary composite force budgeting**: `stationary_composite_resources.py` lacked an explicit `remaining_bytes < 2` guard when computing split host/device force tile budgets.

## Decision

1. **Dedicated strict-FP64 Rys-quadrature Direct through-`f` value and derivative engines** built in a whole-program CUDA object library `generativeqc_direct_rys` (`CUDA_SEPARABLE_COMPILATION OFF` in `cmake/GenerativeQCCuda.cmake`), decoupled from `-rdc=true` `generativeqc_direct_native`:
   - `tools/generate_direct_rys_tables.py` generates `src/scf/cuda/direct_rys_tables.cuh` (`nroots = 1..7`, 90-digit Stieltjes/Chebyshev interpolation, Boys moment error `<= 1.50e-15`; `eval_rys_chebyshev` and `direct_rys_roots` marked `static __device__ __noinline__` to prevent register explosion across 55 shell classes).
   - `src/scf/cuda/direct_rys_values.cu` covers all 55 symmetry-canonical `s/p/d/f` shell-quartet classes (`L_total <= 12`, `nroots <= 7`) over the existing `GeneratedShellPairStream` and `PrimitivePairData` caches without extra device allocations, fusing Full J + Full K + Range K (`Long`/`Short`) in a single pass with:
     - zero global `atomicAdd(class_head)` (cyclic descending-Schwarz striding + `chunks_per_bra` ket-chunking);
     - four specialization tiers: ket-chunked `small` (`N <= 16`, inline `eval_boys_f0` for `ss|ss`), 8-thread `subwarp` (`16 < N <= 81`, 4 independent quartets/warp using `__syncwarp(sw_mask)`), 32-thread `warp` (`81 < N <= 360`, zero SMEM atomics, `__launch_bounds__` capping `REG <= 128`), and 128-thread `cta` (`N > 360`), plus specialized `LR-only` kernels for UHF/standalone LR K;
     - zero-host-sync half-scatter + post-symmetrization (`direct_rys_check_density_symmetric_kernel` + `direct_rys_symmetrize_matrix_kernel`) when owning all active classes on symmetric RHF densities, with exact fallback for UHF and non-symmetric densities.
   - `src/scf/cuda/direct_rys_derivatives.cu` covers `FullCombined`, `FullSeparate`, `LongRangeOnly`, and `FusedRsh` energy derivatives for `direct_maximum_shell_angular == 3U` using ket-chunked `small`, 8-thread `subwarp` (`kRootBatch = 2`), and batched `(root, axis)` `warp` and `cta` kernels, while keeping `direct_maximum_shell_angular <= 2U` on the incumbent indexed block-domain kernels to preserve existing `s/p/d` cursor contracts.
   - Wired into `src/scf/cuda/direct_coulomb.cpp` and `src/scf/cuda/direct_jk.cpp` with diagnostic opt-outs `GENERATIVEQC_DISABLE_DIRECT_RYS_VALUES=1` and `GENERATIVEQC_DISABLE_DIRECT_RYS_DERIVATIVES=1`, preserving all canonical work-census (`plan->canonical_work_count != nullptr`), mixed-precision, and bounded fallback contracts.
2. **SM120 1e force miscompilation fix**: Marked `fill_coulomb_r0_tet` `static __device__ __noinline__` in `python/generativeqc_compiler/integral/one_electron_derivatives_cuda.py`.
3. **Strict FP64 Direct VV10 cold-seed skip**: Added `strict_direct_vv10_skip_seed` in `src/dft/cuda_ks.cpp` (with `GENERATIVEQC_VV10_COLD_SEED_STAGE=1` opt-in restore) so strict FP64 Direct `wb97m-v-rks` on custom/unpruned grids anchors VV10 directly without a wasted semilocal seed stage.
4. **Force budget edge-case guard**: Added `remaining_bytes < 2` guard in `python/generativeqc_compiler/method/stationary_composite_resources.py`.

## Rejected alternatives

- **Hybrid AOT `s/p/d` streaming Full J/K + Rys `s/p/d` LR-K + Rys `f` (V5)**: Measured via `nsys` on 12-atom `def2-TZVPD`; the existing AOT `sm_120` *streaming* Full J + Full K kernels took `~1.2 s`/Fock across two passes, regressing 12-atom cold from `49.85 s` (V4) to `80.76 s` (V5). Replacing the hybrid split with single-pass fused 8-thread subwarp Rys over all 55 classes (V6) dropped 12-atom cold to `45.97 s` and warm to `4.58 s`.
- **Enabling `GENERATIVEQC_KS_INCREMENTAL_DIRECT_JK=1` on strict OMol25**: Setting `incremental_direct_jk` disables `nonlocal_outer_active` (`src/dft/cuda_ks.cpp`), forcing full VV10 NLC evaluation on every iteration (`24 x 1.05 s = 24.1 s` overhead on 12 atoms), regressing both cold (`58 s`) and warm (`13.06 s`).
- **Enabling `GENERATIVEQC_KS_FIXED_ANCHOR_DELTA=1` on strict `1e-10/1e-8/1e-12` tolerances**: Timed out (`> 180 s` on 12 atoms); fixed-anchor delta is designed for relaxed application-budget tolerances, not strict FP64 closure.
- **Global `atomicAdd(class_head)` work queue in Rys kernels (V1)**: Launching `174,080` threads hammering one 4-byte counter caused `44-90 ms` atomic stalls per launch and `> 300 s` timeout on 12 atoms; replaced by zero-contention cyclic descending-Schwarz striding + `chunks_per_bra` ket-chunking.
- **Dispatching `s/p/d`-only (`L_max <= 2`) LR derivatives to Rys**: Violated native `s/p/d` indexed block-domain cursor tests (`owner->force_cursor == products * pages + worker_blocks`); gating Rys derivatives to `direct_maximum_shell_angular == 3U` keeps both `s/p/d` contracts and `def2-TZVPD` through-`f` acceleration intact.

## Invariants

- Strict FP64 scientific parity against independent references (`<= 1e-8 Eh` energy, `<= 1e-7 Eh/Bohr` force) with zero production dependency on PySCF/GPU4PySCF.
- Preserve `direct_jk_plan.hpp` predicates, canonical work-census (`plan->canonical_work_count`), `GENERATIVEQC_DISABLE_DIRECT_RYS_VALUES=1` / `GENERATIVEQC_DISABLE_DIRECT_RYS_DERIVATIVES=1` bounded fallbacks, and exact UHF / non-symmetric density handling.
- In 8-thread subwarp kernels, every warp barrier and collective predicate MUST pass the 8-bit subwarp mask `sw_mask = 0xffU << ((threadIdx.x & 31U) & ~7U)` (`__syncwarp(sw_mask)`, `__all_sync(sw_mask, ...)`, `__shfl_down_sync(sw_mask, ...)`) because sibling subwarps in the same warp diverge across independent ket loops.
- `generativeqc_direct_rys` must remain a separate whole-program (`CUDA_SEPARABLE_COMPILATION OFF`) library so `-rdc=true` `generativeqc_direct_native` is not recompiled during Rys iterations.

## Evidence

All real-GPU tests and benchmarks ran on RTX 5090 (`sm_120`) through finite Slurm `srun --partition=main --gres=gpu:5090:1` jobs using `sccache 0.16.0` (final V6 build: 13 compilations, 0 failures, 0 cache errors).

### Complete-endpoint Direct `WB97M-V/RKS` / `def2-TZVPD` (spherical, unpruned `48x16x32`, strict FP64)

| System | Engine | Cold (s, it) | Warm (s, it) | Moved (s, it) | Moved-Warm (s, it) | Max `|dE|` (Eh) | Max `|dF|` (Eh/Bohr) | Gate |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **12 atoms** (`232` AOs) | GPU4PySCF 1.8.1 (ref) | `271.24` (45) | `18.46` (1) | `153.50` (38) | `18.49` (1) | ref | ref | ref |
| 12 atoms | `origin/master` (`587886656`) | `196.39` (34) | failed gate | failed gate | failed gate | `4.32e-12` | **`1.141`** | **FAIL** |
| 12 atoms | V2 (CTA Rys) | `85.87` (34) | `9.50` (1) | `56.03` (20) | `9.50` (1) | `4.95e-12` | `7.67e-11` | PASS |
| 12 atoms | V3 (Warp Rys) | `54.70` (34) | `6.67` (1) | `36.81` (20) | `6.73` (1) | `5.23e-12` | `7.21e-11` | PASS |
| 12 atoms | V4 (`REG<=128`, half-scatter) | `50.91` (33) | `6.08` (1) | `34.29` (20) | `6.08` (1) | `5.34e-12` | `3.22e-11` | PASS |
| 12 atoms | V5 (Hybrid AOT `s/p/d` + Rys `f`) | `81.82` (33) | `6.09` (1) | `52.84` (20) | `6.13` (1) | `2.56e-12` | `2.92e-11` | PASS |
| **12 atoms** | **V6 (Subwarp Fused + Ket-Chunk + Batched Force)** | **`45.97` (33)** | **`4.58` (1)** | **`30.65` (20)** | **`4.60` (1)** | **`5.06e-12`** | **`4.00e-11`** | **PASS (5.90× cold / 4.03× warm vs GPU4PySCF)** |
| **24 atoms** (`464` AOs) | GPU4PySCF 1.8.1 (ref) | `493.85` (39) | `57.38` (1) | `459.25` (38) | `57.40` (1) | ref | ref | ref |
| **24 atoms** | **V6** | **`251.56` (28)** | **`29.04` (1)** | **`182.15` (19)** | **`28.97` (1)** | **`2.61e-12`** | **`3.62e-10`** | **PASS (1.96× cold / 1.98× warm / 2.52× moved vs GPU4PySCF)** |

- **12-atom cold-seed A/B (V6)**: Default (`strict_direct_vv10_skip_seed=true`) `45.97 s (33 it)` vs `GENERATIVEQC_VV10_COLD_SEED_STAGE=1` `45.99 s (34 it)`.
- **48-atom & 96-atom scaling / VRAM on V6**:
  - 48 atoms: `prepare = 2.16 s`, 1-iter `nsys` breakdown = `~38.8 s`/Fock + `16.0 s`/VV10, `18.05 GB / 31.35 GB` VRAM.
  - 96 atoms: `prepare_batch` with `("energy", "forces")` succeeds in `5.99 s`, `20.56 GB / 31.35 GB` VRAM.
- **One-electron SM120 FD verification**: `H2O/sto-3g/RHF` FD error `0.191` → `4.34e-10 Eh/Bohr`; `H2O/def2-TZVPD/RHF` FD error `1.04e-9 Eh/Bohr`.
- **Verification gates**:
  - `python3 tools/check_scf_structure.py` (`271` modules, `0` errors) and `python3 tools/check_compiler_structure.py` (`643` modules, `0` errors).
  - Python tests (`test_one_electron_derivatives.py`, `test_direct_shell_derivative_owner.py`, `test_resident_rsh_source_schedule.py`, `test_stationary_composite_resources.py`, `test_direct_derivative_fallback_policy.py`, `test_direct_bounded_queue_pages.py`, `test_ks_incremental_default_policy.py`, `test_application_precision_admission.py`): **199/199 passed**.
  - Native `./build/generativeqc_cuda_fock_provider_tests`: all 9 targeted suites (`--public-schwarz-only`, `--generated-j-budget-only`, `--compensated-j-only`, `--spd-range-only`, `--canonical-work-only`, `--mixed-census-only`, `--lr-domain-only`, `--canonical-values-only`, `--range-response-only`) **PASS**. Note: `--eri-tiles-only` (`enqueue_cuda_direct_eri_tile`) already fails identically on clean `origin/master` (`587886656`) on `sm_120`.
  - `compute-sanitizer --tool memcheck` on converged 3-atom Direct `WB97M-V/RKS` / `def2-TZVPD` energy + forces (`20` iterations): **0 errors**.

## Consequences

- Adds ~`300 KB` generated Chebyshev Rys table header (`direct_rys_tables.cuh`) and two standalone CUDA translation units (`direct_rys_values.cu`, `direct_rys_derivatives.cu`) that compile in ~2–3 minutes with `sccache`.
- Eliminates reliance on `-rdc=true` bounded quartet fallback for all strict-FP64 through-`f` Direct RSH J/K/force production workloads while preserving all bounded fallbacks and test opt-outs.

## Revisit when

- Adding `g`-shell (`L_max == 4`) Direct support (requires extending `generate_direct_rys_tables.py` to `nroots <= 9` and quartet class masks beyond 55 classes).
- Optimizing 48–96 atom diffuse-basis (`def2-TZVPD`) `pp|pp` / `dp|ps` throughput further: at 48 atoms, compact water clusters still retain ~34M `pp|pp` quartets (`6.41 s`/Fock) limited by RTX 5090 1/64 FP64 pipe, 24 KB static SMEM occupancy (4 warps/SM), and global `atomicAdd` density; dynamic SMEM opt-in, density-screened bra/ket pair compaction, or mixed-precision proposal schedules can accelerate large-cluster scaling further.
- Upgrading NVCC past 12.9.86 if `sm_120` `cicc` fixes inlining of `fill_coulomb_r0_tet`.

## References

- Base commit: `origin/master` (`587886656`)
- Branch: `perf/omol25-direct-20261204`
- Files: `tools/generate_direct_rys_tables.py`, `src/scf/cuda/direct_rys_tables.cuh`, `src/scf/cuda/direct_rys_values.{hpp,cu}`, `src/scf/cuda/direct_rys_derivatives.{hpp,cu}`, `src/scf/cuda/direct_coulomb.cpp`, `src/scf/cuda/direct_jk.cpp`, `src/dft/cuda_ks.cpp`, `cmake/GenerativeQCCuda.cmake`, `tools/check_scf_structure.py`, `python/generativeqc_compiler/integral/one_electron_derivatives_cuda.py`, `python/generativeqc_compiler/method/stationary_composite_resources.py`
