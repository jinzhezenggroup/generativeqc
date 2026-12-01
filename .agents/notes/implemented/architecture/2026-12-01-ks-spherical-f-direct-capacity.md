# Decision: Charge concurrent Direct through-f owners

Status: implemented
Date: 2026-12-01

## Problem

A planned spherical PBE-RKS energy/force endpoint retained the dense
canonical Direct source, then ran out of its *local* allowance before the
generated shell derivative owner could be retained. Slurm job 2427 measured
181,737 bytes left when the generated owner needed 224,197 bytes before
optional storage. The same endpoint without a plan completed at six Focks.
Larger outer host or device budgets did not change the local allowance.

## Decision

Derive dense Cartesian canonical capacity from the same inventory used by
its allocator. Count it alongside the generated shell resources and the
one-electron shell-index lease for prepared spherical through-f KS. Optional
canonical sort/scan storage cannot displace the generated force lease under
a device ledger. The dense canonical contraction is the bounded fallback.

## Invariants

Do not restore the unrelated optional MD-J margin, weaken stationary force
admission, or consume an externally granted device cap as a local estimate.
The canonical source and generated shell source coexist; sharing their AO
dimension does not mean their scratch buffers can be charged just once.
