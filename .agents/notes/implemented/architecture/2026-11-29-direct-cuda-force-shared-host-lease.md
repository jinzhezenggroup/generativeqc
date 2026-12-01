# Decision: Admit native Direct CUDA KS force fleets on shared host leases

Status: implemented
Date: 2026-11-29

## Problem

The Direct CUDA KS host lease only admitted energy replay. The existing native
endpoint already supports analytic LDA/PBE forces for a narrower authenticated
domain, but admitting those forces without charging their additional host
state would make the shared cap incomplete.

## Decision

Keep the existing energy-only private prepare bridge and add a versioned
force-capable bridge. Force leases are available only for the existing
all-electron Direct FP64 LDA/PBE RKS/UKS, device-fused, no-seed host-pool
domain. Native preparation verifies force support for every item; the Python
batch path refuses compatibility force fallback. Hessians, fitted providers,
corrections, response, and unqualified methods remain outside this lease.

Charge the host-side stationary AO-map bytes from the existing native
`CudaStationaryCapacity` authority and the aggregate `3*Natom` force output
extent as serialized workspace. Retained Direct Fock host capacity continues
to use the same native envelope as energy preparation. The one-byte-short
failure occurs before copying topology or creating device providers.

## Rejected alternatives

- Reusing the CUDA device stationary estimate as host capacity: the device
  receipt does not describe the host AO-map offsets or returned force vector.
- Allowing an energy lease to upgrade on a later force replay: that would
  exceed the lease's declared workspace and make behavior depend on replay.
- Falling back to Python stationary forces after native lease admission: the
  admitted direct endpoint must remain the authority for method and backend.

## Invariants

- A force resource plan must explicitly include `energy` and `forces`.
- An energy-only lease exposes only energy and remains force-refusing.
- The prepared native force capability is checked for every item before the
  batch is published; missing capability never selects Python fallback.
- Host retained bytes add across leases; the largest workspace is serialized
  under the shared ledger until each prepared owner is destroyed.
- Device evidence is not reused as host-capacity evidence.

## Evidence

Focused GPU validation is retained in `tests/python/test_native_direct_cuda_ks_host_pool.py`.
The force lease is compared to the pre-existing unpooled native endpoint at
identical initial, warm, and displaced geometries; exact and one-byte-short
host-capacity cases also verify lease lifetime and zero device allocation on
host admission refusal. The force cases cover PBE-RKS and LDA-UKS; do not infer
qualification for other LDA/PBE method-spin combinations without their own
native endpoint evidence.

## Consequences

Force-capable leases reserve the native stationary host map and force-output
extent even when a particular small molecule does not use an AO map. The
normal unpooled route and energy-only lease semantics are unchanged.

## Revisit when

Extend the property mask only when the complete native host inventory and
prepared native capability are available for the additional consumer.

## References

- `src/api/ks_cuda_host_budget.hpp`
- `src/api/c_api_batch.cpp`
- `src/methods/dft_method.cpp`
- #2227 (R5)
