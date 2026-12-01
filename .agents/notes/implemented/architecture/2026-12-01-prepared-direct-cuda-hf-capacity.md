# Decision: Quote Direct CUDA HF from the prepared topology

Status: implemented
Date: 2026-12-01

## Problem

Direct CUDA HF can execute above 16 public AOs, but the bounded resource
planner used a small-solver shape quote and rejected those calculations before
admission. This was a planner limit, not an execution or numerical limit.

## Decision

Use the actual prepared fleet grouping and the production layout builders for
the Direct arena, eigensolver and ECP staging. Retain the geometry-independent
small-solver query for metadata-only plans. The prepared quote can create a
temporary eigensolver probe to query workspace; it must retire that probe and
must not evaluate the physical endpoint or mutate a retained execution owner.

## Invariants

The fleet reserves the sum of retained arenas and declared provider allowances
plus the maximum serialized setup or retry. The queried batch dimension for a
warm numerical retry is one item, not its original bucket size. Transient ECP
and Hückel setup are in that envelope, not additional provider candidates.
Query failure is not evidence that a smaller layout will run. Retain the
execution owner's existing page-shrink and provider-admission decisions. The
inventory excludes CUDA context and opaque provider retention beyond the
declared allowance; this is not a device-free or process-memory guarantee.

## Evidence

RTX 5090 qualification used two bucket shapes of 21 and 28 AOs and three
members, plus an ECP fleet. Independent PySCF used the bundled primitives, not
a similarly named basis with different decimal values. Slurm 12917 passed
cold/warm energy and forces within `2e-8 Eh` and `3e-6 Eh/bohr`, exact host
and device capacity, one-byte-short refusal, and singleton CLI/Python device
peak agreement. Existing ECP replay tests use the new prepared quote without
adding endpoint executions. Slurm 12920 repeated the boundary and scientific
checks at 35 and 42 AOs, covered both spin routes of 23-AO AuH replay, and
observed an actual singleton core retry after seeded target exhaustion. The
retry had no rejected device allocations and left zero ledger bytes at close.
No throughput or H100 scaling claim follows.

## References

- #3170 (large-system probe), #3381 (Direct page shrink)
- [Resource planning](../../../../docs/maintainer/resource_planning.md)
