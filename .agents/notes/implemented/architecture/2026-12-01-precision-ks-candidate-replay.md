# Decision: Suspend KS candidates with resolved native replay inputs

Status: implemented
Date: 2026-12-01

## Problem

An audited precision fleet retired its native candidate, but recreating it
required Python to rebuild the scientific request and prepare it a second time.

## Decision

For admitted warm-enabled KS owners, stage an immutable native recipe with the
seed snapshot. It contains original systems and the resolved execution, grid,
SCF and provider controls, not prepared providers, grids, or density buffers.
The facade keeps the thin context/ledger shell alive until retry or close.
Price the copied recipe above the existing seed/plan envelope, including during
sequential audits. The resume transaction builds on the original device ledger,
checks the per-item property boundary, restores and consumes candidate history,
and publishes the new batch only after those operations succeed.

## Invariants

- A failed rebuild or restore does not consume the recipe or seed slot.
- An explicitly cleared seed slot permits cold construction of the same method.
- Sidecar, modeled host-lease, and unsupported method owners retain the existing
  nonoverlapping path. Insufficient host headroom never forces a recipe copy.
- No auditor seed can initialize a candidate, and the audit's scientific
  identity and requested accuracy remain independent of the candidate recipe.

## Rejected alternatives

Do not keep the old prepared batch suspended in place: its allocations and
provider reservations would still compete with the independent audit.

## Evidence

`test_ks_candidate_replays_without_python_preparation` forbids candidate Python
preparation after first suspension, injects a retryable native failure, and
checks normal and explicitly cleared seed histories across complete audits.
