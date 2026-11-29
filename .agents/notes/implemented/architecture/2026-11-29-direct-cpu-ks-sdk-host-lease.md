# Decision: Expose a bounded Direct CPU KS SDK fleet lease

Status: implemented
Date: 2026-11-29

## Problem

The native SDK could prepare named KS fleets, while shared modeled host leases
were unavailable for ordinary Direct CPU KS. Callers needed a local per-fleet
limit and a shared limit spanning live prepared owners, including owners created
from separate CPU contexts.

## Decision

Expose the Direct CPU lease through the C ABI and the C++ `Batch` wrapper. Native
admission derives capacity from each actual system and named program, then
reserves the fleet's retained bytes and largest serialized workspace. A local
effective cap limits each fleet. The shared ledger enforces the sum of retained
bytes across live leases plus the largest workspace among those leases, and
serializes preparation and replay on that workspace.

At the #3224 source baseline, the admitted program identities were the named
all-electron strict-FP64 Direct CPU LDA/PBE RKS and UKS programs. Force
reservation requires KS export and prepared analytic-force capability for
every item. The requested property set
is fixed at preparation. This lease does not expand the broader method/backend
capabilities available elsewhere in the SDK; in particular that baseline did
not admit hybrids or the CPU PBE DF-J/ECP path added in #3224.

The returned batch owns the lease independently of the `HostResources` metadata
handle. The `Context` remains a lifetime dependency and must outlive the batch.
An admission refusal publishes neither the batch nor a lease and does not retry
without the budget.

## Rejected alternatives

- Admit by the broad KS family or by a same-name custom graph. The retained and
  workspace inventory is tied to the four catalog LDA/PBE spin programs, so
  family-level matching could promise capacity for an unmodeled execution.
- Treat each workspace as permanently additive in the shared cap. The ledger
  serializes workspace use, so capacity is correctly modeled as summed retained
  bytes plus the largest live workspace.
- Let a batch upgrade an energy lease when a caller later requests forces. The
  force layout and prepared force capability must be reserved and checked before
  publication.

## Invariants

- Both the effective local cap and shared pool cap must admit the modeled peak.
- The shared lease tracks retained capacity until batch destruction and keeps
  the largest active workspace in its peak calculation.
- A shared workspace lock covers setup and replay across contexts using the same
  pool.
- Only ENERGY and ENERGY | FORCES are lease property sets; force replay requires
  KS export and force capability for every item.
- The modeled capacity does not claim to bound allocator overhead or process RSS.

## Evidence

`CpuKsDirectHostAdmission` uses `CpuKsHostFleetResources`, whose peak is retained
bytes plus the maximum workspace. `HostResourceLease` applies the shared
sum-plus-maximum rule and retains the ledger independently of the public
metadata handle. The catalog identity query in
`src/methods/named_ks_catalog.cpp` limits this route to LDA/PBE RKS/UKS.

## Revisit when

Extend the whitelist only when the same prepared native owner has a reviewed
retained/workspace inventory and force-capability checks for additional
programs.

## References

- #2227 and base #3224
- `src/api/ks_cpu_direct_host_budget.hpp`
- `src/runtime/host_resource_ledger.hpp`
- `docs/user/native_cpp.md`
