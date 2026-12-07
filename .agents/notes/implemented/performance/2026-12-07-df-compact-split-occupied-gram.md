# Decision: Add Compact Split-K Occupied DF Gram Schedule for Low-FP64 GPUs

Status: implemented
Date: 2026-12-07

## Problem

On high-SM, low-FP64-throughput GPUs (`occupied_gram_library_capable == false`, e.g., RTX 5090 `sm_120`, 170 SMs), compact packed-DF occupied exchange (`K = weight * U^T U` with `nbf = 60–256`, `k = naux * nocc = 5,000–30,000`) missed `df_occupied_gram_splits` because its incumbent gate required `n >= 384` and `reduction >= 32768`. It therefore fell back to cuBLAS `dsyrk`, which dispatched `cutlass_80_tensorop_d884syrk_lower_32x32` with only ~10–16 CTAs across 170 SMs (`86.1 ms` across 26 calls on `C6H12O/rxn5941:9`).

## Decision

1. Added `df_occupied_gram_compact_schedule(n, reduction, capacity, chunk_out)` in `python/generativeqc_compiler/method/df_occupied_gram_cuda.py` (preserving `df_occupied_gram_splits` unchanged for `n >= 384`):
   - For `32 <= n < 384` and `reduction >= 1024`, selects a 32-aligned reduction `chunk >= 512` targeting `~192` active lower-triangle CTAs, strictly bounded by `splits <= 64` and `splits * n * n <= capacity` inside the existing `exchange_intermediate` scratch (`0` extra allocations).
   - Parameterized `df_occupied_gram_partials` with a defaulted `int chunk = 32768` parameter and wired `chunk` through `launch_split_occupied_gram` and `df_occupied_exchange.cpp`.
   - Updated `df_plan_setup.cpp` (`gram_capability_needed`) so `cuda_device_facts` is queried for compact packed plans too, keeping full-rate FP64 devices (`occupied_gram_library_capable == true`, e.g., H100) on their library BLAS path unchanged.

## Rejected alternatives

- **Lowering `df_occupied_gram_splits`'s `n >= 384` threshold with a fixed `chunk = 32768`**: rejected because `k = 21,547 < 32,768` would still produce only 1 split (10 CTAs on 170 SMs).

## Invariants

- Zero atomics, deterministic ascending slice reduction order, bit-exact symmetry (`K[i, j] == K[j, i]`), CUDA graph capture/replay safety, and `0` extra device memory.
- Full-rate FP64 devices (`occupied_gram_library_capable == true`) continue to use BLAS unchanged.
- `df_occupied_gram_splits` keeps its exact contract for `n >= 384`.

## Evidence

- `tests/python/test_df_occupied_gram.py`: verifies Python/C++ schedule parity, capacity bounds, and 32-alignment for compact and large bases.
- `tests/python/test_df_occupied_gram_cuda.py`: verifies compact `(122, 21547, chunk=1088)` and `(60, 7182, chunk=512)` under CUDA graph capture + replay against cuBLAS and long-double dot oracles (`<= 2e-10`) and bit-exact symmetry.
- Source-matched cold alternating RTX 5090 benchmark vs `origin/master` recorded in the PR body.

## Consequences

- Cuts occupied DF Gram exchange on RTX 5090 by ~6–7x (`~86 ms -> ~12 ms` on `rxn5941:9`) with zero impact on H100 or memory footprint.

## Revisit when

- If cuBLAS adds a high-occupancy split-K `dsyrk` kernel for `N <= 256, K >= 4096` on low-FP64 consumer GPUs.

## References

- `python/generativeqc_compiler/method/df_occupied_gram_cuda.py`
- `src/scf/cuda/df_jk_kernels.hpp`
- `src/scf/cuda/df_jk_kernels.cu`
- `src/scf/cuda/df_occupied_exchange.cpp`
- `src/scf/cuda/df_plan_setup.cpp`
