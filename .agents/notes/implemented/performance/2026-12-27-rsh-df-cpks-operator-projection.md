# Decision: Project hybrid and RSH DF CPKS operators with whitened-slice symmetrization

Status: implemented
Date: 2026-12-27

## Problem

For RKS hybrid and range-separated hybrid (RSH) density-fitting (DF) analytic
Hessians such as `gqc-rxn-3c` (`def2-mSVP` / `def2-svp-rifit`), the CUDA CPKS
solver previously refused dense operator projection (`can_seed_fitted_operator`
rejected `exchange.present` and `source.correction`, and required `nao > 96`).
Every Cartesian column therefore ran iterative GMRES with full physical grid +
DF J/K Fock replays (`866` induced Fock actions on ethanol, `1,156` on benzene,
accounting for `73.7s` of a `248.1s` benzene Hessian on RTX 5090).

When projecting the whitened DF operator directly in the OV basis, a subtle
precision hazard also appeared under `density_fitting_relative_threshold=1e-8`:
multiplying raw three-center integrals by $V^{-1/2}$ amplifies $\sim 10^{-14}$
floating-point asymmetry in `raw[pair, q]` by $\sim 1/\sqrt{10^{-8}} = 10^4$
into `W_pij` (`[naux, nao, nao]`). Because the physical induced Fock action
symmetrizes `W_p D W_p^T` in AO space while the dense OV operator forms
`C_v^T W_p C_o`, that $\sim 10^{-10}$ asymmetry caused the Cholesky solution's
physical residual check to fail on `benzene` (`1.91e-9 > tol=1.88e-9`).

## Decision

1. Symmetrize every AO slice of whitened `[naux, nao, nao]` DF panels in place
   (`symmetrize_whitened_slices`) immediately after the cuBLAS `whiten()` GEMM
   so $W_p = W_p^T$ bit-exactly for both `fitted_panel` and `range_whitened`.
2. Extend `can_seed_fitted_operator`, `retain_transition_builder`, and
   `seed_fitted_operator` in `src/dft/cuda_ks_wb97mv_response.cu` to project
   RKS hybrid and RSH DF operators (when `fitted_hybrid_blas` is active,
   `nao >= 32`, `points >= 4096`, no nonlocal grid/correlation, and cuBLAS
   integer dimension bounds hold):
   - Primary whitened `fitted_panel` (when `exchange.present`):
     $+4 L_{ov} L_{ov}^T + 2 k_1 (L_{ov}^{\text{swap}} + L_{vv} L_{oo}^T)$.
   - Primary raw `fitted_panel` (when `!exchange.present`, e.g., pure-Coulomb
     primary with long-range DF exchange): existing raw Coulomb projection
     $+4 (W T)^T (W T)$.
   - Optional long-range whitened `range_whitened`:
     $+2 k_2 (L_{ov}^{\text{swap}} + L_{vv} L_{oo}^T)$.
   - Auxiliary-tiled $L_{vv} L_{oo}^T$ accumulation (`aux_tile = min(naux, 32)`)
     to keep workspace bounded within the caller's explicit device budget.
3. Pass `can_seed_fitted_operator(shape) && has_transition_builder()` into
   `retain_cpks_factor(...)` in `src/dft/cuda_ks_wb97mv_hessian.cu` so the
   existing Cholesky (`dpotrf`/`dpotrs`) initial-guess solver + mandatory
   physical residual audit applies uniformly to pure, hybrid, and RSH DF
   Hessians.

## Rejected alternatives

- **Relaxing the physical residual tolerance**: rejected because the discrepancy
  was real operator inconsistency caused by unsymmetrized `W_pij`, not benign
  roundoff; symmetrizing `W_pij` eliminates the root cause at negligible cost
  (one memory-bound pass during preparation).
- **Skipping the physical residual audit after Cholesky `potrs`**: rejected;
  every column still performs the mandatory physical Fock check and falls back
  to GMRES if a non-PSD or ill-conditioned operator ever disagrees with the
  physical action.
- **Unconditionally assuming `fitted_panel` is whitened whenever `fitted_range`
  is set**: rejected because functionals with zero short-range HF exchange and
  long-range DF exchange keep `fitted_panel` in raw `[nao*nao, naux]` layout.

## Invariants

- Every whitened `[naux, nao, nao]` DF tensor produced by `whiten()` under
  `fitted_hybrid_blas` is bit-symmetric ($W_{p,\mu\nu} = W_{p,\nu\mu}$).
- `spec.exchange.coefficient` carries the signed RKS prefactor $k = -c_x / 2$,
  consistent with `D = 2(C_v X C_o^T + C_o X^T C_v^T)` giving
  $2 k = -c_x$ in the OV Hessian operator.
- Every dense Cholesky solution remains gated by the physical Fock residual
  check and bounded fallback to iterative GMRES.
- Nonlocal grids/correlations, UKS, unsupported corrections without
  `fitted_range`, and oversized rotation spaces remain safely on iterative
  replay.

## Evidence

Measured on NVIDIA GeForce RTX 5090 (`fp64`, `def2-svp-rifit`,
`density_fitting_relative_threshold=1e-8`, wide budget):

- `gqc-rxn-3c` `benzene` (`nbf=138, naux=372`, 36 coords):
  `hessian_cpks` `73,718 ms -> 4,677 ms` (`15.8x`), `response_iterations = 0`,
  `induced_fock_actions` `1,156 -> 72` (`16.1x` fewer), `sym = 2.65e-9`,
  `tr = 7.87e-10`, `max|H - baseline| = 1.24e-7`.
- `gqc-rxn-3c` `ethanol` (`nbf=84, naux=228`, 27 coords):
  `hessian_cpks` `13,020 ms -> 839 ms` (`15.5x`), `response_iterations = 0`,
  `induced_fock_actions` `866 -> 54` (`16.0x` fewer), `sym = 1.82e-9`,
  `tr = 1.42e-10`, `max|H - baseline| = 5.98e-8`.
- `b3lyp-rks` and `pbe0-rks` DF (`def2-svp` / `def2-svp-rifit`) `ethanol`:
  `response_iterations = 0` with symmetry, translational invariance, and central
  FD column parity verified on RTX 5090.

## Consequences

- Hybrid and RSH DF RKS Hessians within the dense CPKS operator budget solve all
  Cartesian columns in 0 GMRES iterations (2 physical Fock evaluations per
  column: RHS + physical residual audit).
- Preparation adds one symmetric-slice pass over whitened DF panels and a
  one-time `dpotrf` factorization (~19 ms on benzene).

## Revisit when

- Extending dense CPKS projection to UKS hybrid/RSH DF Hessians or to larger
  molecules where `rotations` exceeds the dense Cholesky memory/work cap and
  low-rank or preconditioned iterative solvers become preferable.

## References

- `src/dft/cuda_ks_wb97mv_response.cu`
- `src/dft/cuda_ks_wb97mv_hessian.cu`
