# Decision: Compose native CPU KS and D4 in one shared host lease

Status: implemented
Date: 2026-11-29

## Decision

Admit the complete named PBE, PBE0, and B3LYP RKS/UKS graphs with ordinary
D4(BJ-EEQ-ATM), using the same all-electron Direct FP64 envelope as their
uncorrected owners. As with the electronic lease, scientific force support
must be validated for every prepared item before publishing a force budget.
The native D4 inventory comes from the retained correction runtime itself;
preparation sums its plan and execution bytes into the lease's retained
capacity and checks its separate equal-share dispersion cap. It does not
lend that capacity to another batch's KS workspace.

Only an energy-only or complete native force plan drops the redundant
standalone D4 force-peer allowance. An energy-only plan cannot replay
forces, and a native force plan cannot switch to Python stationary forces.
Nonsealing compatibility plans keep the old allowance; other corrections,
ECP, fitting, packed storage and preliminary guesses are outside this lease.
The legacy PBE-D4 RKS alias projects the same electronic graph for sizing and
supplies the complete named graph for native preparation and diagnostics.

## Evidence

`test_named_d4_resources.py` covers ragged exact and one-byte-short capacity,
rollback, warm replay, release and force-peer exclusion, plus a shared-pool
endpoint against PySCF and a pinned dftd4 gradient. The six catalog identities
also pass independent PySCF and dftd4 total energy and force comparisons in
`test_treutler_endpoints.py`. The lease is modeled numerical capacity, not RSS.

## References

#2227; #3231; `docs/user/ks_options.md`.
