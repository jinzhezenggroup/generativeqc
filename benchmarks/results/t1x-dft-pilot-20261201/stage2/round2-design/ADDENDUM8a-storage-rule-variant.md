# Addendum 8a (Claude): the storage-rule variant and the trace scope

Claude fixed this at about 13:10Z on 2026-12-06, after the paper session answered. It was fixed before any addendum‑8 stack result. It replaces addendum 8 §5 items 1 and 2. Codex receives it at the addendum‑8 checkpoint.

## 1. The variant: (N′), narrow, measured-only

Any production packed-single selection proposed after the stack is limited to the configurations the 21 controls measured. In terms of operator, owner role, rank, size and memory, a configuration qualifies only when all of the following hold:

- **Calculation type.** It is a singleton restricted CUDA FP64 fit with spherical orbital shells through d and auxiliary shells through g.
- **No nonlocal correlation.** No control used VV10. This is the same operator guard as #3577 (`nonlocal_correlation`).
- **Concurrent erf owner.** A concurrent long-range (erf) exchange owner exists, either fitted or refused before materialization.
  - The full-range J/K owner is packed only under this condition.
  - The erf owner is packed only when its response is admitted and its retained rank is deficient, as in SCOPE.md.
- **Measured size envelope.** It falls inside 64–124 spherical AOs and 376–761 auxiliary functions.
  - Any later extension from tune or development edge controls needs Claude's review.
  - The auxiliary bound stays **below 1,024** in every case.
- **Explicit auxiliary bound.** The rule and the PR body state that bound. At 1,024 or more auxiliary functions, the Automatic whitening policy tries a Cholesky factor for full-rank single packed owners (`src/scf/cuda/df_plan_setup.cpp:984–986` at `3d570e0b2`). The explicit bound keeps the printed eigendecomposition statement true for the new owners by rule.
- **Both plans fit.** Automatic would otherwise keep a dense tensor, and the checked single-packed plan fits through SCF and force. An explicit layout or capacity contract keeps its selection. If the packed quote refuses, the existing Automatic plan applies.

**Reasons.**
- All 21 controls had a concurrent erf owner. Under (N′) the ωB97X target behaves exactly as under the broader variants.
- Unlike (W) and (N), (N′) does not reach any of the following: RHF or global-hybrid RI‑JK owners, the VV10 conditions, or the 12-atom water ωB97M‑V row.
- The paper describes defaults as measured where they apply, and (N′) matches that.

## 2. Traces

- The paper session does not need per-condition traces on the other cohorts. Under (N′), none of them falls inside the rule. Drop the addendum 8 §5 item 2 script.
- Runtime traces are needed only for what the final measurement prints. These are the per-arm, per-grid route counts in 7a §3, which now also cover the packed selection.

## 3. Unchanged

- The 7a §2 item 3 confirmations still apply.
- Tell the paper session before any arm is adopted.
- The ADDENDUM6 hard stop on a production storage-selection PR still holds until Claude's review of the addendum‑8 checkpoint.
