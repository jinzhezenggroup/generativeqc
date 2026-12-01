# Decision: Native CPU KS auditor recipe

Status: proposed
Date: 2026-12-01

## Problem

The default strict CPU KS calculator resolves its deterministic initial guess to
native Hückel. Rejecting every preliminary-guess policy prevented the detached
KS recipe from building an independent native auditor, so an otherwise admitted
Direct PBE/LDA force audit returned to Python calculator preparation.

## Decision

Admit only native Hückel preliminary starts for the bounded all-electron,
restricted, FP64, Direct CPU LDA/PBE force recipe. Recreate that start from the
captured basis/topology and the requested moved coordinates. The auditor gets
its own native batch and history identity; the candidate density is not copied.
Keep other preliminary strategies, provider hooks, fitted plans, corrections,
and live sidecars outside this admission and retain their bounded fallback.

## Rejected alternatives

- Reusing the candidate density would make the audit warm-start dependent and
  would not be an independent reference.
- Admitting all preliminary SCF kinds would expand both the native audit work
  and its resource proof without being needed for the ordinary automatic CPU
  Hückel lane.
- Reconstructing an audit calculator in Python would retain the production
  ownership seam the native recipe is intended to retire.

## Invariants

- The immutable native recipe owns original system/basis inputs; only validated
  finite coordinates and explicit audit-role controls vary at replay.
- Strict audit and tighter verification use separate solver identities and
  candidate/auditor seed slots.
- Native `NOT_IMPLEMENTED` remains the bounded non-admission signal. Other
  native errors do not silently fall back after partial auditor preparation.
- Existing headroom checks and sidecar/provider exclusions remain in force.

## Evidence

- CPU `generativeqc` target builds with `sccache` 0.16.0.
- `tests/python/test_precision_batch_native_suspend.py`: 8 passed, including
  moved-geometry PBE force finite difference, native-only auditor preparation,
  distinct strict/tighter controls, and stale-recipe failure atomicity.
- On the patch's CPU product, cold, warm, moved and moved-warm H2/STO-3G
  PBE energy/force matched independent reconverged PySCF finite differences
  within 2.5e-14 Eh and 1.21e-8 Eh/Bohr. Twelve interleaved pairs on that
  same product compared native auditor preparation with forced portable
  preparation, including prepare, all four complete phases and close. The
  paired median ratio was 0.99266. Both arms used eight Fock builds per phase,
  four in the auditor, and retained the same numeric seed bytes.

## Consequences

The default supported CPU Direct KS audit can avoid Python scientific plan
reconstruction. This does not qualify GPU execution, full production fleet
performance, or other preliminary-guess strategies.

## Revisit when

Add another start strategy only after its recipe inputs, native ownership,
independence, and host-headroom accounting have equivalent executable evidence.
