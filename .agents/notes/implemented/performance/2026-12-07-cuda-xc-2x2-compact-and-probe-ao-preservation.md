# Decision: 2x2 register-blocked compact XC kernels, single-pass FP64 occupied density, and AO probe preservation

Status: implemented
Date: 2026-12-07

## Problem
On low-FP64-ratio consumer GPUs (e.g. RTX 5090), compact-batch meta-GGA XC
contractions are bottlenecked by shared/global memory traffic in 16x16 tiles,
redundant `an`/`wm` loads on diagonal meta-GGA jets, smaller default point-batch
budgets on medium grids (256–511 AOs, 131k–524k points), and invalidated
occupied-MO factors after rejected speculative final-state probes.

## Decision
1. **2x2 register-blocked compact batch kernels (`xc_tile_batch_cuda.py`)**:
   - Add `batch_density_products_2x2` (FP64/FP32 dense and provisional occupied)
     and `batch_local_diagonal_potentials_2x2` (FP64/FP32 diagonal-jet local
     potentials). Each 16x16 CTA computes a 32x32 output tile (4 outputs/thread)
     in the exact same ordered FMA sequence as the 16x16 kernels, doubling
     register reuse, halving global/shared loads, and skipping `an`/`wm` loads
     on the fast path of diagonal jets (`jet >= 1`).
   - Certified non-provisional occupied density keeps `batch_density_products`
     so its directed-rounding certificate storage remains unchanged.
2. **Single-pass exact O(N_occ) FP64 occupied density (`xc_tile_batch_cuda.py`)**:
   - In `launch_batch_density`, whenever `occupied.coefficients` is supplied,
     dispatch `launch_batch_density_typed<double, true>` even if
     `layout.fp32_contractions` is active: single-pass O(N_occ) FP64 projection
     is faster than 2-pass exponent-scaled FP32 projection and keeps density
     features exact FP64.
3. **Meta-GGA point-batch budget & occupied-factor retention (`cuda_ks.cpp`)**:
   - Lower the meta-GGA large point-batch threshold from `nao >= 512 && npoint >= 524288`
     to `nao >= 256 && npoint >= 131072` so medium `grid_level=2` systems receive
     the same bounded 1 GiB / 64-tile compact batch budget.
   - Mark `occupied_xc_frame_ready` when `prepare_cold_fitted_factor()` succeeds
     on unchunked solves.
   - Preserve `tmp1` (the proposal's exact AO canonical `C`) across rejected
     speculative final-state probes on restricted fitted-exchange solves by
     borrowing the dead Coulomb matrix buffer `j`, retaining
     `occupied_fitted_factor_ready` (`ri_k_occupied`) for the next iteration.

## Rejected alternatives
- **Replacing the certified non-provisional occupied kernel with 2x2**: rejected
  to avoid duplicating directed-rounding error-bound emission in a rarely hit
  path while capturing all provisional and dense compact-batch time.
- **Allocating an extra AO matrix buffer for speculative probes**: rejected
  because `j` is guaranteed dead after Fock assembly/diagnostics and matches
  `elements = n * n` for `spins == 1`.

## Invariants
- 2x2 kernels preserve the exact per-entry reduction ordering and overflow
  fallback semantics of the 16x16 kernels.
- `j` is only borrowed when `spins == 1`, `fitted_exchange`, `!root_following.active()`,
  `!incremental_direct_jk`, and `warm_factor_replay_enabled()`, after Fock
  assembly/diagnostics are complete and across `probe_current_final_state()`
  which never touches `j`.

## Evidence
- Host & simulator tests: `test_xc_compact_batches.py` (extended with 5 new 2x2
  kernel oracle checks), `test_ks_mixed_retry_handoff.py`,
  `test_xc_occupied_resources.py`, `test_ks_point_batch_resources.py`,
  `test_cuda_ks_local_ao_capability.py` (299 passed).
- RTX 5090 GPU tests: `test_xc_occupied_features_cuda.py` (272 passed).
- RTX 5090 cold endpoint benchmarks (median of 3 runs, `origin/master` vs PR):
  - `C16H34` (50 atoms) `r2scan-3c` (`grid_level=2`) energy: `3639.9 -> 3170.0 ms`
    (`-12.9%`, `1.148x`, `|dE| = 0.00e+00 Eh`).
  - `C20H42` (62 atoms) `r2scan-3c` (`grid_level=2`) energy+forces: `6055.7 -> 5415.8 ms`
    (`-10.6%`, `1.118x`, `|dE| = 0.00e+00 Eh`, `max|dF| = 5.80e-14 Eh/bohr`).
  - `C16H34` (50 atoms) `r2scan-3c` (`grid_level=2`) energy+forces: `4586.3 -> 4122.7 ms`
    (`-10.1%`, `1.112x`, `|dE| = 0.00e+00 Eh`, `max|dF| = 8.06e-14 Eh/bohr`).
  - `C30H62` (92 atoms) `r2scan-3c` (`grid_level=2`) energy: `8804.8 -> 8506.0 ms`
    (`-3.4%`, `1.035x`, `|dE| = 0.00e+00 Eh`, isolating the pure 2x2 kernel gain).
  - `C16H34` (50 atoms) `wb97m-v-rks/def2-svp` DF energy+forces: `43570.5 -> 42863.9 ms`
    (`-1.6%`, `|dE| = 2.27e-13 Eh`, `max|dF| = 8.52e-12 Eh/bohr`).

## Consequences
Compact-batch XC code size increases modestly in `xc_tile_batch_cuda.py`, with
full CPU-simulator and RTX 5090 test coverage.

## Revisit when
Compact-batch XC moves to tensor-core or persistent-CTA warp-specialized
schedules on future CUDA architectures.
