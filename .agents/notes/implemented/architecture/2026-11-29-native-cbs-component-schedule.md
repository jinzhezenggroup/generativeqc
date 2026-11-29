# Decision: Make native CBS own component schedules

Status: implemented
Date: 2026-11-29

## Problem

Native code already owns the CBS coefficients and convergence allocation, but
Python independently chose which basis groups share an endpoint, the primary
and companion methods, the fitting mode, and how component roles combine. That
left multiple frontends able to schedule the same plan differently.

## Decision

Add a constant-storage native query that consumes the extrapolation plan, three
basis identities, spin selection and fitting selection. It returns the correction
slot, primary-first basis groups, fitting modes, role masks and combined
coefficients. Python consumes and validates that receipt before constructing and
executing endpoint calculators. Basis/Hamiltonian preflight, component execution
and final observable composition remain Python-owned in this slice.

## Rejected alternatives

Reconstructing groups from method labels in Python would keep schedule policy out
of the native authority and could diverge from native convergence allocation.
Dropping a zero-coefficient role would also hide a requested observable and
change component diagnostics. Moving endpoint execution into this query would
mix schedule planning with resource admission and solver lifetimes.

## Invariants

- The low and high identities differ; correction may reuse either or be distinct.
- Every one of the six plan roles appears exactly once, including zero-weight roles.
- Equal method/basis roles share one scheduled endpoint with a combined coefficient.
- The correction slot is derived from the same identities used by convergence planning.
- Schedules are primary-first and retain the selected spin and fitting model.
- Invalid inputs or inconsistent plans leave the native output unchanged.

## Evidence

The native correlation-policy test covers both spins, all three correction slots,
and conventional, correlation-fitted and full-fitted selections. It checks role
coverage, primary order, fitting modes, zero-weight shared MP2, plan consistency
and failure-atomic output. The Python schedule transport test covers the same
selection matrix. `test_ccsdt_cbs.py` passes 150 tests with the source-built policy
adapter; no molecular endpoint is substituted by this metadata query.

## Consequences

Python no longer contains a second CBS method/basis grouping rule. The schedule
is reusable by a later native execution transaction, but this change does not
make a complete native CBS endpoint or add backend/resource admission.

## Revisit when

Move sequential endpoint preparation and execution into a native transaction
when that owner can preserve the existing independent group budgets, cleanup
order, diagnostics and failure-atomic publication.

## References

- #2227, R6 native CCSD(T)/CBS orchestration
- `generativeqc_cbs_schedule_query_v1`
- [CBS ownership and concurrency](../../../../docs/user/ccsdt_cbs.md)
