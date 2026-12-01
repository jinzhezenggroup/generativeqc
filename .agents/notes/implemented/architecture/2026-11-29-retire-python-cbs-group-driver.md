# Decision: Retire the Python CBS group driver

Status: implemented
Date: 2026-11-29

## Decision

All admitted CBS facade calls use the sequential native transaction. The only
remaining Python group-driver branch was triggered by an external
`ResourceBudget`, which canonical correlated `Calculator` construction already
refused before component execution. Reject it explicitly at the facade
boundary instead of retaining a second driver with no admitted electronic path.

## Invariants

Do not reinterpret a whole-calculation cap as `correlation_memory_budget_bytes`
or silently drop it. A future external budget must cover the actual per-group
allocations and their lifetimes before it can be admitted. Existing correlation
workspace caps and method-specific convergence policies remain in effect.

## Evidence

Python contract tests inject detached receipts at the native execution boundary.
Linked tests cover native owners and independent CPU/CUDA endpoint checks.

## References

#2227, #3242, #3243
