# Decision: require the Direct CUDA HF fleet inventory

Status: implemented
Date: 2026-12-01

## Decision

Direct CUDA HF portfolio planning now requires the allocation-free native
fleet query. A selected runtime with allocator leaf capacities but no fleet
query can no longer synthesize a resource plan through Python. Library-free
CPU planning and the CUDA execution owner's bounded allocation retries do
not change.

## Evidence

The differential test compares compiled per-item rows and ragged fleet
totals against the previous host bound and separate arena/ECP maxima. Public
tests require missing-symbol refusal, phase/identity parity for the native
owner, and unchanged exact and byte-short host/device admission.

## References

#2227, #933; `docs/maintainer/resource_planning.md`.
