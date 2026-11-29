# Decision: Native precision-audit seed disposition

Status: proposed
Date: 2026-11-29

## Problem

Prepared precision fleets already use native typed decisions for candidate
classification and retry, but Python still decides whether an independent
auditor restores or discards its retained seed. Fallback verification must
remain cold, and neither candidate nor auditor may consume the other's history.

## Decision

Use a small native query to select one of four dispositions from the audit role,
seed presence, and model-identity match: cold start, restore, drop stale, or keep
a matching regular-audit seed unused during fallback verification. Python keeps
ownership of seed snapshots, restore calls, solver callbacks, staging, and
cleanup; only the typed decision moves to native code.

## Rejected alternatives

- Keep the role/identity decision in Python: this leaves a production lifecycle
  decision outside the native precision owner.
- Restore an auditor seed for fallback verification: fallback is an independent
  strict check and must not inherit regular-audit history.
- Share candidate and auditor snapshots: separate histories preserve independent
  audit ownership and avoid hidden proposal-state coupling.

## Invariants

- A matching audit seed is restored only for a regular FP64 audit.
- A matching seed remains retained but unused during fallback verification; a
  stale seed is dropped before solver work.
- A missing native query fails closed before prepared-fleet work begins.
- Native policy reads no seed data, runs no callback or solve, and assumes no
  ownership of Python snapshots.
- Existing retry count, failure publication, and cleanup behavior remain owned
  by the existing controller and resource owners.

## Evidence

- Native contract tests cover all role/presence/identity combinations, malformed
  facts, and output transactionality.
- Python tests exercise fail-closed symbol checks, regular auditor replay, cold
  fallback, and preservation of the auditor's distinct snapshot after fallback.
- The independent CPU H2 RHF/STO-3G endpoint compares prepared energy and forces
  against PySCF and checks cold first-audit / warm replay behavior.

## Consequences

The decision matrix is explicit and independently testable in native code while
Python remains the sole owner of opaque snapshot lifetime. This adds a required
native symbol for prepared precision fleets; older libraries fail closed rather
than silently reinstating Python policy.

## Revisit when

Revisit if native execution takes ownership of snapshots, if fallback semantics
change, or if a future typed native precision runtime owns the complete audit
lease lifecycle.

## References

- Issue #2227, R4 precision fleet cutover.
- PR #3227, required stacked parent for native candidate disposition.
