# Decision: Three-estimator discarded-space error auditing and progressive refinement for sparse local-CC

Status: implemented
Date: 2026-12-13

## Problem

Issue #184 (`[LCC03]`) requires turning sparse local-CC truncation controls (`pno_lo/hi`,
`pao_lo/hi`, `fit_lo/hi`, `pair_lo/hi`, `pair_energy_lo/hi`, `tno_lo/hi`, `triple_lo/hi`)
from static uncalibrated knobs into auditable, budget-aware error estimators and adaptive
refinement over the unified native sparse engine (`src/posthf/smooth_dlpno_sparse.*`).
Because coupled-cluster correlation energies are nonvariational, local truncation errors can
cancel across pairs or switch sign between total and relative (interaction) energies; a
single scalar signed heuristic can hide large cancellation or near-degenerate PNO/TNO
boundary rank crossings.

## Decision

Add a dedicated single-stack adaptive error-estimation and refinement module in
`src/posthf/smooth_dlpno_adaptive.{hpp,cpp}` layered directly on `compute_sparse_dlpno_cpu`
(supporting both CPU and bucketed CUDA via `use_cuda`):

1. **Cohesive threshold ladder (`LocalCcThresholdProfile`)**:
   - `Loose`, `Normal`, `Tight`, `VeryTight`, and `Canonical` profiles that tighten all
     spatial/domain/PNO/TNO/pair-energy cutoffs together via `apply_local_cc_profile`.
   - Every profile preserves the single-stack sparse engine (zero duplicate CC/triples math).
2. **Three explicit error estimators (`estimate_discarded_space_error`)**:
   - **Discarded occupation spectrum & boundary sensitivity**: inspects per-pair discarded
     PNO occupations, discarded PAO Gram eigenvalues, and discarded TNO Gram eigenvalues,
     flagging near-degenerate boundary modes (`boundary_rank_crossing_risk`) and reporting
     dominant error sources (`pno_truncation`, `pao_domain`, `pair_screening`, `tno_truncation`,
     `coupled_refinement`, `none`).
   - **Perturbative LMP2 virtual-truncation & weak-pair delta**: explicitly exposes the
     signed sum, pairwise absolute sum (`perturbative_mp2_abs_sum_eh`), and cancellation
     ratio (`cancellation_ratio = abs_sum / |signed_sum|`) so nonvariational cancellation
     is always visible rather than silently masked.
   - **Enlarged-test-space coupled delta**: evaluates one tightened probe step on the same
     sparse engine to measure coupled CC energy delta and (when `compute_forces` is active)
     max/RMS Cartesian force delta for the `#185` force-aware handoff.
3. **Budget-aware progressive refinement controller (`compute_adaptive_sparse_dlpno`)**:
   - Fails closed on invalid tolerances, invalid step budgets, inverted profile bounds, or
     invalid memory budgets before running any local-CC calculation.
   - Advances monotonically through the threshold ladder up to `max_profile` /
     `max_refinement_steps`, stopping early on `target_met`, `budget_exhausted`,
     `max_profile_reached`, or `canonical_reached`, and recording marginal cost per mHa
     (`marginal_sec_per_mha`) and complete per-step telemetry.

## Rejected alternatives

- **Separate DLPNO adaptive engine or dense canonical error probe**: Rejected because
  computing canonical references at runtime defeats bounded local-CC scaling and violates
  the single-stack local-CC architecture (`src/posthf/smooth_dlpno_sparse.*`).
- **Single signed scalar error estimate**: Rejected because weak-pair and PNO truncation
  errors frequently have opposite signs; hiding the pairwise absolute sum and cancellation
  ratio risks false confidence on relative/interaction energies.
- **Modifying only `pno_lo/pno_hi` during refinement**: Rejected because PAO domains,
  local fitting domains, pair-energy cutoffs, and TNO/triple thresholds jointly govern
  local-CC accuracy; tightening only PNO cutoffs stalls at the remaining domain floor.

## Invariants

- All adaptive evaluations must delegate through `compute_sparse_dlpno_cpu` (including
  `use_cuda = true` bucketed CUDA execution) with zero duplicated CC/triples solvers.
- Signed and absolute perturbative deltas plus `cancellation_ratio` and
  `boundary_rank_crossing_risk` must remain explicitly exposed in `DiscardedSpaceErrorEstimate`.
- Invalid adaptive inputs and memory/step budget exhaustion must fail closed or report an
  explicit `AdaptiveStopReason` rather than silently falling back to canonical CC.
- When `compute_forces = true` and `target_force_error_eh_per_bohr > 0`, refinement must
  satisfy both the energy and force targets before reporting `target_met`.

## Evidence

Verified on `n1` RTX 5090 (`RelWithDebInfo`, `sm_120`, `GENERATIVEQC_CUDA_FAST_COMPILE=OFF`,
`sccache 0.16.0`) via `generativeqc_smooth_dlpno_adaptive_tests` (5/5 tests passed):

- Synthetic unit tests verify fail-closed input validation, nonvariational cancellation
  ratio detection, and PNO/TNO boundary rank-crossing detection.
- Held-out water-dimer DF-CCSD(T0) calibration shows monotonic convergence across
  `Loose -> Normal -> Tight` against canonical DF-CCSD(T0):
  - Total energy error: `6.542e-4 -> 3.869e-4 -> 1.611e-4 Eh`
  - Interaction energy error: `3.066e-4 -> 1.163e-4 -> 4.311e-5 Eh`
  - Discarded occupation / perturbative MP2 estimators decrease monotonically alongside true error.
- Held-out `CH3OH` CCSD(T0) adaptive refinement (`Loose` start) converges in 3 steps to
  `Tight` (`stop=target_met`, true canonical error `1.262e-4 Eh`).
- Force-aware adaptive refinement on `H2O2` (`#185` handoff) converges to `Tight` with
  `max |F - F_canon| = 4.664e-5 Eh/bohr` and central-FD force parity `1.055e-7 Eh/bohr`.
- Live RTX 5090 CUDA bucketed adaptive refinement on water-dimer CCSD(T0) matches CPU to
  `|E_gpu - E_cpu| = 0.000e+00 Eh`.

## Consequences

- Adds a clean, self-contained adaptive controller (~550 lines implementation, ~470 lines
  native/GPU tests) with zero new runtime dependencies and full CPU/CUDA parity.
- Adaptive refinement with enlarged-test-space coupled probes incurs one extra tightened
  solve per refinement decision; callers with tight runtime budgets can cap
  `max_refinement_steps`, `max_profile`, or disable coupled probes for estimator-only audits.

## Revisit when

- Per-pair heterogeneous adaptive PNO/PAO tightening (adjusting individual pair cutoffs
  inside a single sparse solve instead of stepping cohesive global profiles) becomes
  profitable on large (>50-atom) systems.
- Open-shell UHF local-CC adaptive refinement is promoted to production alongside RHF.

## References

- Issue #184 (`feat(local-cc): estimate discarded-space errors and adapt pair/domain budgets [LCC03]`)
- `src/posthf/smooth_dlpno_adaptive.hpp`, `src/posthf/smooth_dlpno_adaptive.cpp`
- `tests/native/test_smooth_dlpno_adaptive.cpp`
