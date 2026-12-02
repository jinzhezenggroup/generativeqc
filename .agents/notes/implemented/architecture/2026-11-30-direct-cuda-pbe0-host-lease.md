# Decision: Share the prepared Direct CUDA PBE0 host lease

Status: implemented
Date: 2026-11-30

## Decision

The Direct CUDA host pool admits all-electron, through-d, FP64 PBE0 RKS
with the matched exact full-range J/K composition and existing fused XC
schedule. Native stationary force capability remains an independent per-item
gate. Reuse the Direct provider envelope: J and K share the same Fock owner;
the exchange matrix belongs to its device arena. The host lease reserves
retained topology, the Fock envelope, stationary AO offsets and force
publication, plus the serialized workspace.

## Invariants

This path requires selected native device inventory before host admission.
The device ledger excludes the optional automatic incremental anchors and
Direct resident-source host cache from this PBE0 domain. Do not allow either
cache, external preliminary seeds, fitted or range-separated exchange, or a
correction provider onto this lease without separately accounting for it.
The mixed CPU/CUDA pool adds retained bytes and uses one workspace ceiling.
Its modeled reservation, the public planning estimate, and process RSS are
different quantities; none may stand in for another.

## Historical evidence

On RTX 5090 (Slurm 12773), the admitted PBE0 exact/below-cap, cold/warm/moved,
and release test passed with the incumbent LDA/PBE host-pool cases. On the
frozen #2937 Budget5 water96 PBE0/def2-SVP spherical geometry, using tile 1024
and no preliminary seed, Slurm 12774 admitted 4,015,387,636 modeled CUDA host
bytes (1,161,243,749 declared device bytes). One fewer shared host byte was
rejected before device allocation. Sharing with a live Direct CPU PBE0 H2
lease admitted exactly 4,015,491,892 host bytes and released both leases to
zero. Complete cold/warm energy and forces passed the archived independent
oracle with 15/1 Fock builds and 78.89/8.86 s; the different seed policy
precludes a timing comparison against the prior auto-seed run.

The replay retains the measured domain explicitly even if a later stationary
profile admits broader angular coverage. These receipts inform the design;
they do not by themselves qualify the replayed linked product.

## References

- #2227, R2; frozen #2937 Budget5 water96 packet.
- `src/api/ks_cuda_host_budget.hpp`, `src/scf/ks_direct_fock_host_capacity.hpp`.
- `tests/python/test_native_direct_cuda_ks_host_pool.py`.
