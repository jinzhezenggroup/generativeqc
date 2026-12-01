# Decision: Suspend sidecar-free precision candidates atomically

Status: implemented
Date: 2026-11-30

## Decision

For a warm-enabled prepared candidate with no Python sidecars, one native
history transaction stages the replacement seed and post-export per-item
transfer diagnostics, publishes the numeric history, and destroys and clears
the candidate batch. The Python facade stages model identity, metadata and
host checks before the call and publishes its metadata only on success. It
then closes the now-empty facade context and resource handles before preparing
an independent audit.

## Invariants

A capacity, export, or diagnostic failure leaves the old numeric history and
the live batch handle in place. A resident export can have attempted device
movement even on failure; the facade may observe that movement without
replacing the original error. A sidecar borrowing a native batch must be
closed before native destruction; those candidates retain the ordered facade
path. This does not migrate auditor construction, candidate reconstruction,
or progressive cross-model setup.

## Evidence

Native warm seed capacity/snapshot suites exercised transactional consumption,
restoration and rollback. Host precision tests passed, including real RHF
cold and warm independent audits, byte-capacity failure, and missing-protocol
failure before candidate execution. Slurm 12781 passed four selected CUDA
audit/transport tests, including frozen candidate and auditor replay.

## References

- #2227 R4; `src/api/precision_paired_seed_lease.hpp`,
  `src/api/c_api_warm_seed.cpp`, `python/generativeqc/_precision_batch.py`.
