# Decision: Bounded Adaptive HF Stage/Source Selection in the Native Progressive Controller

Status: implemented
Date: 2026-12-12

## Problem

Issue #192 (`PROG04`) previously delivered the deterministic two-stage native
progressive HF controller (`generativeqc_progressive_hf_execute_v1`), native
planning (`generativeqc_hf_plan_query_v1`), native final verification
(`generativeqc_hf_verify_final_v1`), and Python policy/guard/ledger primitives
(`progressive_policy.py`, `progressive_guard.py`, `progressive_ledger.py`).
However, production runs could only execute a fixed two-stage
`source -> target` schedule: they could not adaptively skip staging on tiny,
same-cost, tight-budget, or ill-conditioned targets, nor stop early vs. promote
across a bounded multi-stage candidate source schedule inside the native owner.

## Decision

1. **Pure native decision owner (`src/scf/progressive_adaptive.hpp`):**
   Implemented deterministic conditioning, cost-ratio, budget-headroom, and
   enter/release hysteresis helpers in C++ mirroring `progressive_guard.py`
   semantics, plus bounded CPU AO overlap-metric conditioning
   ($\kappa(S) = \lambda_{\max}/\lambda_{\min}$) via `integrals::cross_overlap`
   and `tensor::cpu_symmetric_eigen`.
2. **Additive transactional C ABI (`include/generativeqc/progressive_hf.h`,
   `src/api/c_api_progressive_hf.cpp`):** Added
   `generativeqc_progressive_hf_execute_adaptive_v1` accepting 0 to 4 ordered
   candidate sources and caller-owned `AdaptiveHFPolicy` bounds. The native
   controller owns preflight, adaptive skipping/early-stopping/promotion,
   source-to-source and final source-to-target density projection, mandatory
   exact target execution with strict cold fallback, RAII cleanup keeping at
   most two prepared HF fleets live simultaneously, and the post-cleanup
   independent fixed-density target physical residual audit.
3. **Thin Python facade (`python/generativeqc/progressive_controller.py`,
   `python/generativeqc/_progressive_native.py`):** Added `AdaptiveHFPolicy`,
   `AdaptiveHFPlan`, `AdaptiveProgressiveHFResult`, `make_adaptive_hf_plan`,
   and `run_adaptive_progressive_hf`. Missing native protocol or unsupported
   custom calculators fail closed without duplicating adaptive orchestration in
   Python. Existing `progressive_policy.rank_refinement_candidates` extracts
   any stage `ErrorEvidence` before crossing the C ABI; `finalize_hf_verification`
   and `audit_runtime_ledger` audit actual executed work across all stages.

## Rejected alternatives

- **Python-owned adaptive loop:** Rejected because `#2227` established single
  native runtime ownership for progressive HF and a parallel Python controller
  would duplicate lifecycle, RAII cleanup, and projection/audit state.
- **Generic CC/DFT/local/rank adapters or learned/homotopy staging:** Explicitly
  out of scope per maintainer triage (2026-11-29); this slice is bounded to
  RHF/UHF basis/operator staging with strict exact-target verification.
- **Relaxing final target convergence or skipping the physical audit when a
  source stage looks close:** Rejected; source stages remain initialization
  proposals only and never certify target accuracy.

## Invariants

- The exact target model, tolerances, FP64 final arithmetic, and independent
  fixed-density physical residual audit are never weakened or skipped.
- Every executed source stage—including failed or projection-rejected stages—is
  retained in `executions`, `diagnostics["sources"]`, and total Fock-build /
  iteration counts.
- At most two prepared HF fleets are live simultaneously, and every prepared
  batch/context is closed strictly before the independent physical audit runs.
- Poor overlap conditioning ($\kappa(S) > \text{maximum\_overlap\_condition}$),
  missing/excessive estimator conditioning, exhausted budget, failed source SCF,
  or rejected projection all fail closed to strict cold target execution.

## Evidence

- Native C++ suite (`generativeqc_progressive_hf_tests`): unit tests of
  controls, hysteresis band, estimator conditioning, and budget headroom plus
  end-to-end `execute_adaptive_v1` tests (transactional invalid-arg guards,
  tiny-target skip, single-source, multi-stage hysteresis stop vs. promote,
  overlap conditioning fallback, projection rejection fallback).
- Python suite (`tests/python/test_progressive_adaptive.py` + existing
  progressive suites): verifies `execution_owner == "native-adaptive-v1-cpu"`
  with Python stage/audit/verification helpers monkeypatch-forbidden, full
  hysteresis/conditioning/budget/fallback matrix, `audit_runtime_ledger`
  agreement, and PySCF parity (`<1e-10` Ha energy, `<1e-8` Ha/Bohr forces) for
  Direct/DF RHF and UHF.
- Held-out CPU endpoint ablation (default `initial_guess="auto"`,
  `energy_tolerance=1e-13`, `density_tolerance=1e-11`, `physical_residual_tolerance=1e-8`,
  including full setup, execution, cleanup, and independent native physical audit):

| Case | $\kappa(S_t)$ | Target-only (ms / f) | Fixed 2-stage (ms / s+t+a) | Adaptive (ms / s+t+a) | Adaptive Decision / Reason | $\|\Delta E\|_{\text{PySCF}}$ | $\|\Delta F\|_{\text{PySCF}}$ |
| :--- | ---: | ---: | ---: | ---: | :--- | ---: | ---: |
| H2 eq (tiny Direct, `def2-svp`) | — | 30.1 / 12+1 | 29.6 / 4+9+1 | 29.7 / 0+12+1 | `target_only/tiny_target` | 9.1e-15 | 7.0e-13 |
| H2O same-basis (DF `def2-svp`) | 1.35e2 | 33.5 / 20+1 | 55.0 / 11+14+1 | 33.0 / 0+20+1 | `target_only/cost_ratio` | 3.9e-12 | 4.8e-12 |
| H2O tight-budget (DF `def2-svp`) | 1.35e2 | 33.1 / 20+1 | 41.2 / 9+19+1 | 33.2 / 0+20+1 | `fallback_target_only/budget_exceeded` | 3.8e-12 | 4.8e-12 |
| N2 eq (`aug-cc-pvtz`, ill-cond) | 1.04e6 | 9151 / 77+1 | 9895 / 8+fb+1 | 9138 / 0+77+1 | `fallback_target_only/overlap_conditioning` | 2.4e-09 | 1.4e-08 |
| N2 comp (`aug-cc-pvdz`, ill-cond) | 1.15e7 | 556.4 / 100+1 | 635.5 / 8+fb+1 | 553.4 / 0+100+1 | `fallback_target_only/overlap_conditioning` | nc | nc |
| H2 comp (`aug-cc-pvtz`, ill-cond) | 1.63e8 | 517.5 / 100+1 | 585.3 / 4+fb+1 | 515.2 / 0+100+1 | `fallback_target_only/overlap_conditioning` | nc | nc |
| CH4 eq (DF `def2-tzvp`, 2-cand) | 5.09e4 | 417.2 / 16+1 | 508.3 / 9+15+1 | 589.3 / 9+15+1 | `single_source/stopped_within_hysteresis` | 9.8e-12 | 3.4e-11 |
| CO eq (DF `def2-tzvp`, 2-cand) | 3.85e4 | 383.5 / 20+1 | 513.5 / 12+17+1 | 654.5 / 12+17+1 | `single_source/stopped_within_hysteresis` | 3.0e-12 | 1.1e-11 |
| NH3 eq (Direct `def2-svp`, 2-cand) | 2.00e2 | 88.2 / 20+1 | 95.7 / 9+20+1 | 105.9 / 9+20+1 | `single_source/stopped_within_hysteresis` | 1.4e-13 | n/a |
| H2O eq (Direct `def2-svp`, 2-cand) | 1.35e2 | 43.3 / 18+1 | 51.2 / 9+19+1 | 66.3 / 19+16+1 | `promoted_source/promoted_beyond_hysteresis` | 2.8e-14 | n/a |
| OH radical (DF-UHF `def2-svp`) | 7.93e1 | 24.7 / 27+1 | 33.9 / 11+29+1 | 34.3 / 11+29+1 | `single_source/none` | 2.7e-12 | 3.9e-13 |

Honest tradeoff note:
- Adaptive cleanly eliminates wasted staging work on tiny targets, same-cost
  sources (-40% wall time on `H2O def2-svp->def2-svp`), tight budgets (-19%
  wall time), and ill-conditioned diffuse bases (-7.6% to -12.9% wall time on
  `N2`/`H2` `aug-cc-pvdz`/`aug-cc-pvtz`).
- On well-conditioned small/medium CPU molecules with default MINAO
  (`initial_guess="auto"`), MINAO already starts near the converged target
  density, so staged `sto-3g` projection saves only 0–3 target Fock builds
  while adding source setup and trial+final projection overhead (making
  `target-only` faster on wall time for those cases).

## Consequences

- Multi-candidate runs (`>= 2` admissible sources) currently perform a trial
  `system_projection::evaluate` to measure `projection_residual` before
  deciding stop vs. promote, and then `FleetPlan::initialize_from` runs the
  final projection into `target_batch`. This adds one extra CPU projection pass
  (~50–80 ms at `nao=60`) when stopping early at stage 0.

## Revisit when

- Larger target bases or GPU Direct-HF workloads where target Fock builds
  strongly dominate setup/projection cost make reusing the trial projection
  density directly inside `FleetPlan::initialize_from` worthwhile.
- Future issues introduce non-HF progressive adapters (DFT grid/XC or local
  correlation) with their own independent error/verification owners.

## References

- Issue #192 (`PROG04`), `#2227` (`R4.4`)
- `include/generativeqc/progressive_hf.h`, `src/scf/progressive_adaptive.hpp`,
  `src/api/c_api_progressive_hf.cpp`
- `python/generativeqc/progressive_controller.py`,
  `python/generativeqc/_progressive_native.py`
- `docs/user/progressive_hf.md`
