# Decision: Decouple hybrid and RSH DF nuclear Hessian contraction via fixed-weight HVP and split-K GEMM

Status: implemented
Date: 2026-12-27

## Problem

In hybrid and range-separated hybrid (RSH) density-fitting (DF) analytic
Hessians such as `gqc-rxn-3c` (`full_df` + `range_df`), each Cartesian column
previously evaluated the moving-weight nuclear contraction
`CudaDfNuclearResponse::contract(...)` together with an extra `hvp_action`.
Because the moving-weight term touches stationary first derivatives on every
shell group—not just groups incident to the moving atom—`contract()` scanned
all groups on all $3N$ columns ($O(N \cdot N_{\text{groups}})$), accounting for
`118.9s` (`64.5s` range + `54.4s` full) on `benzene` (`def2-mSVP`/`def2-svp-rifit`)
on RTX 5090.

Additionally, folding the decoupled packed lower-triangular relaxation tables
(`M = N = 3N`, `K = n_{\text{pairs}} \cdot n_{\text{aux}} + n_{\text{aux}}(n_{\text{aux}}+1)/2 \approx 3.6\text{M}`
on `benzene`) via a single tall-skinny `cublasDgemm` launched too few blocks to
saturate a 170-SM RTX 5090 (`1,465 ms` for two GEMMs).

## Decision

1. **Decouple hybrid/RSH DF nuclear contraction** whenever explicit device
   budget admits `packed_relaxation` and `nuclear.supports_fixed_weights()`:
   - Per column: run atom-filtered `contract_fixed_weights()` (second-derivative
     curvature touching only shell groups incident to the moving atom) and
     eliminate `hessian_df_*_hvp_action`.
   - Reuse the fixed-density weight tangents `(dW_B_fixed_R, dW_M_fixed_R)` and
     integral derivatives `(dB_L, dM_L)` already computed during
     `hessian_fitted_rhs`, packing their symmetric lower triangles into
     `source->packed_relaxation`.
   - Fold the induced-density DF Fock contribution $F_{\text{df},L} : D'_R$ into
     `xc_relaxation`.
   - Prioritize `range_df` over `full_df` under tight budgets so the slower ERF
     source accelerates first without mis-splitting `full_df.direction`.
   - Preserve exact bounded fallback to moving-weight `contract()` when
     `packed_relaxation` does not fit in remaining device memory.
2. **Split-K strided-batched GEMM for `hessian_df_relaxation`**:
   - Split $K$ deterministically across up to 64 strided-batched cuBLAS chunks,
     reusing the already-finished `xc_relaxation` buffer as the partial-sum
     workspace (zero extra device memory), followed by a fixed-order reduction
     kernel (`reduce_splitk_matrix`) plus a tail GEMM when $K \bmod S \ne 0$.
3. **Broaden `xc_relaxation` and `private_becke_energy()`**:
   - Lift the `wide_cartesian_grid` requirement on `xc_relaxation` (preserving
     medium-AO B3LYP direct `grid_batch` and pure-Coulomb `df_relaxation`) and
     enable `private_becke_energy()` for all wide-grid-capable functionals.

## Rejected alternatives

- **Keeping moving-weight `contract()` for hybrid/RSH DF**: rejected because
  every column redundantly traverses non-incident shell groups (`~4x–6x` excess
  integral derivative work on `ethanol`/`benzene`).
- **Single unsplit `cublasDgemm` for `packed_relaxation`**: rejected because
  `36x36x3.6M` underutilizes GPU SMs (`1,465 ms` vs `45.9 ms` split-K).
- **Atomic accumulation across split-K chunks**: rejected in favor of a
  deterministic ascending-order reduction kernel reusing `xc_relaxation` so
  FP64 summation order is bit-reproducible.

## Invariants

- Packed lower-triangular weighting accounts for off-diagonal multiplicity (`2x`)
  identically for RKS, UKS, spectral, and non-spectral DF metrics.
- `xc_relaxation` is consumed and completed before `hessian_df_relaxation`
  reuses its storage as split-K scratch.
- If `packed_relaxation` cannot be allocated within the caller's explicit device
  budget, execution falls back cleanly to moving-weight `contract()`.

## Evidence

Measured on NVIDIA GeForce RTX 5090 (`fp64`, `gqc-rxn-3c`, `def2-svp-rifit`,
`density_fitting_relative_threshold=1e-8`, wide budget):

- `benzene` (`nbf=138, naux=372`, 36 coords):
  `hessian_df_*_contract` `118.9s -> 20.1s` (`5.91x`), `hvp_action`
  `3.75s -> 0s`, `hessian_df_relaxation` `1,465 ms -> 45.9 ms` (`31.9x`),
  `sym = 2.65e-9`, `tr = 7.87e-10`, `max|H - baseline| = 1.24e-7`.
- `ethanol` (`nbf=84, naux=228`, 27 coords):
  `hessian_df_*_contract` `20.5s -> 5.40s` (`3.80x`), `hessian_df_relaxation`
  `5.37 ms`, `sym = 1.82e-9`, `tr = 1.42e-10`, `max|H - baseline| = 5.98e-8`.
- `tests/python/test_wb97mv_hessian_failure_drain.py`: 2 passed;
  `tests/python/test_gqc_rxn3c.py` Direct RKS+ECP, UKS DF (`NH2`), and
  wide-grid `ethanol`: 3 passed.

## Consequences

- Dense hybrid/RSH DF Hessians within the caller's explicit device budget avoid
  all-atom DF moving-weight contractions and `hvp_action` passes.
- Peak optional device memory increases by `2 * 3N * packed_elements * 8` bytes
  per admitted DF source, strictly bounded by remaining device budget.

## Revisit when

- Streaming or low-rank compression of `(dB_L, dM_L)` becomes necessary for very
  large systems (`nbf > 400`) where `packed_relaxation` exceeds device memory.

## References

- `src/dft/cuda_ks_wb97mv_hessian.cu`
- `src/dft/cuda_ks_wb97mv_df_nuclear.cu`
- `src/integrals/cuda_df_nuclear_response.cu`
