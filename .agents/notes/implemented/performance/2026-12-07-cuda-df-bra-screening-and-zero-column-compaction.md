# Decision: Exact FP64 DF bra-overlap screening and zero-column whitening compaction

Status: implemented
Date: 2026-12-07

## Problem
On extended molecules with 50–100+ atoms, most off-atom orbital shell pairs
$(\mu,\nu)$ are spatially distant and produce exact FP64 zeros in raw three-center
DF tensors $A_{\mu\nu P}$ and their nuclear derivatives. Unscreened raw Hermite
layout/contraction, DF source kernels, DF derivative kernels, and dense metric
whitening ($L^{-1} A$ or $Q_+ \Lambda_+^{-1/2} A$) still spend substantial
arithmetic and memory bandwidth on these zero pairs and zero columns.

## Decision
1. **Exact FP64 Gaussian bra-overlap screening**:
   - In `df_md_layout.hpp` (`transforms_only=true`), skip off-atom primitive
     pairs whose reduced exponent satisfies $\mu R_{AB}^2 > 58$
     ($\exp(-58) \approx 6.5 \times 10^{-26}$, strictly below FP64 rounding noise
     even with normalization and Boys prefactors). Track exact surviving
     `component_count` in `DfMdLayout` so preflight and live `CudaDfMdRaw` device
     bytes remain byte-exact.
   - In `df_md_raw.cu`, skip the auxiliary recurrence loop when
     $\max_h |E_h| \le 10^{-22}$ and zero-initialize raw output tiles so
     screened orbital pairs publish exact zeros.
   - In `df_source_kernels.cu` (`contracted_df`, `build_cuda_df_transformed_tile_kernel`)
     and `df_derivatives.cu` (`contract`), apply the same exact shell-pair bound
     $\mu_{\min} R_{AB}^2 > 58$ using minimum shell exponents before inner
     auxiliary/contraction loops. Same-atom pairs always survive.
2. **Exact zero-column DF metric whitening compaction**:
   - Add `launch_find_nonzero_columns`, `launch_gather_columns`, and
     `launch_scatter_columns` in `df_metric_kernels.{hpp,cu}` testing exact
     inequality `column[row] != 0.0` (no numerical cutoff; `-0.0` is treated as
     zero, subnormals and `NaN` are preserved).
   - In `df_plan_setup.cpp` (`materialize_generated_tensor`), allocate optional
     setup-only index scratch (bypassed when `active_device_resource_ledger` is
     active, gracefully ignored on OOM, freed unconditionally before returning).
     Empty panels zero-fill `output` and skip whitening; panels with `< 85%`
     nonzero columns gather into idle `exchange_contributions`, whiten into idle
     `exchange_intermediate` (Cholesky/spectral/rank-deficient paths), and
     scatter back into zeroed `output`.

## Rejected alternatives
- **Approximate Schwarz/magnitude cutoffs during whitening**: rejected to keep
  the optimization strictly zero-approximation with no tunable threshold.
- **Always compacting regardless of sparsity**: rejected because gather/scatter
  adds memory traffic on compact molecules where >85% of columns are active.

## Invariants
- `cuda_df_md_raw_capacity()` and `CudaDfMdResources::device_bytes` match live
  ledger allocations byte-for-byte even when pairs are screened.
- Same-atom pairs are never screened; zero-column compaction uses exact `!= 0.0`
  and preserves `NaN` columns.
- Active-column scratch is skipped whenever `active_device_resource_ledger` is
  set so strict memory-ledger tests observe unchanged peak allocation.

## Evidence
- Host tests: `tests/python/test_df_md_layout.py` (35 passed, including
  distant-pair `transforms_only` screening and exact `component_count` checks).
- RTX 5090 GPU tests: `tests/python/test_df_zero_column_compaction_cuda.py`
  (4 passed) and `tests/python/test_df_md_raw_cuda.py -k test_mixed_representations_and_geometry`
  (40 passed against libcint oracle with exact `LedgerScope(admitted - 1)`).
- RTX 5090 cold endpoint benchmarks (median of 3 runs, `origin/master` vs PR):
  - `C30H62` (92 atoms) `b3lyp-rks/def2-svp` DF energy: `5385.7 -> 4919.6 ms`
    (`-8.7%`, `|dE| = 5.23e-12 Eh`).
  - `C30H62` (92 atoms) `r2scan-3c` (`grid_level=2`) energy: `8804.8 -> 8047.8 ms`
    (`-8.6%`, `|dE| = 2.27e-13 Eh`).
  - `C20H42` (62 atoms) `b3lyp-rks/def2-svp` DF energy+forces: `4965.6 -> 4639.3 ms`
    (`-6.6%`, `|dE| = 2.27e-13 Eh`, `max|dF| = 1.08e-12 Eh/bohr`).
  - `C30H62` (92 atoms) `b3lyp-rks/def2-svp` DF energy+forces: `7902.9 -> 7449.8 ms`
    (`-5.7%`, `|dE| = 5.23e-12 Eh`, `max|dF| = 1.34e-12 Eh/bohr`).

## Consequences
Adds small setup-only compaction kernels and a single exact exponential bound
across DF raw/source/derivative paths with negligible maintenance overhead.

## Revisit when
A future DF raw-layout refactor introduces sparse pair-list storage directly in
packed `three_center` tensors, making dense zero-column scatter unnecessary.
