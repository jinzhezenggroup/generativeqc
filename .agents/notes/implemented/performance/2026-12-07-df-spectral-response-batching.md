# Decision: Enlarge Truncated Spectral DF Response Panels and Batch Occupied Contractions

Status: implemented
Date: 2026-12-07

## Problem

Range-separated density-fitted forces (e.g., ωB97X with a rank-deficient long-range erf metric) execute `contract_spectral_occupied_exchange` in `src/scf/cuda/df_response_weights.cu`, driven by `src/scf/cuda/df_gradient_bridge.cu`. On `C6H12O/rxn5941:9` (`nbf = 122`, `naux = 743`, `rank = 29`) on RTX 5090 (`sm_120`), profiling (`nsys`) identified two structural inefficiencies in that force pass:

1. `df_gradient_bridge.cu` capped the spectral occupied response auxiliary panel at `std::min<std::size_t>(64, panel_capacity)`, forcing 12 separate passes of `generate_cuda_density_fitting_packed_raw_tile` (`raw_tile`) and 12 shell-derivative contraction panels (`shell_panel`) instead of 2 panels when capacity allowed.
2. `contract_spectral_occupied_exchange` issued 4 per-auxiliary-index cuBLAS GEMMs inside two `for (q = 0; q < a; ++q)` loops (`~3,000` tiny GEMMs totaling `60.3 ms` on RTX 5090).

## Decision

1. **Capacity-bounded 512-auxiliary spectral response panel (`df_gradient_bridge.cu`)**:
   - Raised the spectral occupied tile cap from `64` to `512` (still strictly bounded by `panel_capacity` and the existing `df_spectral_occupied_workspace` allocation retry loop), matching the full-rank fitted occupied derivative tile (`512`).
   - Supplied a `spectral_raw_panels` reader that caches one `tile`-wide packed raw tile in the dead start of `weights` (`tile * n * (n + 1) / 2` doubles) and unpacks `count` slices in one `launch_unpack_df_values` call.
2. **Zero-extra-memory batched `P_Q = C^T A_Q C` and `W_Q = C bar_P_Q C^T` (`df_response_weights.cu`)**:
   - Reused the disjoint dead tail of `weights` (after `tile * n * (n + 1) / 2` doubles) and the dead `fitted` buffer (`a * r * r` doubles, dead during both projection loops) to batch each loop into 1 large `submit_column_gemm` plus 1 `submit_column_batched_gemm`.
   - Retained the exact per-Q loop fallback whenever `read_raw_panels` is absent or the disjoint scratch holds fewer than 2 slices (e.g., `tile = 1`).

## Rejected alternatives

- **Expanding `df_spectral_occupied_workspace` for dedicated batched staging**: rejected because `weights` tail + dead `fitted` already hold `~176` slices for `n = 122, a = 743, rank = 29` with zero increase in device memory or change to capacity queries.

## Invariants

- Exact workspace footprint (`df_spectral_occupied_workspace`) is unchanged; `packed` (`[0, tile*n*(n+1)/2)`) and `unpacked_panel` (`[tile*n*(n+1)/2, tile*n*n)`) never overlap, and `fitted` is only reused before line `fitted = raw_projected * M^{-1/2}` and after `raw_projected = scale * fitted * M^{-1/2}^T`.
- Retained/discarded metric subspace motion (`launch_symmetric_inverse_sqrt_vjp`) and strict FP64 algebra are unchanged.
- Bounded memory pressure continues to step `tile` down cleanly and falls back to per-Q projection at `tile = 1`.

## Evidence

- `tests/python/test_df_spectral_response_cuda.py` (`mode=3` per-slice and `mode=4` batched-panel) verified against long-double AO-space adjoints and finite-difference `expm` subspace-motion oracles across `tile in (1, 3, 11)` with exact-size workspace allocation.
- Source-matched cold alternating complete-endpoint RTX 5090 benchmark vs `origin/master` and independent GPU4PySCF 1.9.3 accuracy verification recorded in the PR body.

## Consequences

- Cuts LR DF force BLAS calls from `~3,000` tiny GEMMs to `~20` large/batched GEMMs and reduces LR DF shell-derivative panels by up to `6x` (12 -> 2) with zero additional device memory.

## Revisit when

- If a future change retains packed raw three-center integrals across SCF-to-force for rank-deficient LR metrics, `spectral_raw_panels` can directly unpack from that retained tensor without regenerating raw tiles.

## References

- `src/scf/cuda/df_gradient_bridge.cu`
- `src/scf/cuda/df_response_weights.cu`
- `tests/native/df_spectral_response_probe.cpp`
- `tests/python/test_df_spectral_response_cuda.py`
