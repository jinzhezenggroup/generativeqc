# Decision: native precision seed-lease byte admission

Status: implemented
Date: 2026-11-29

## Problem

Prepared precision batches retained detached auditor seed histories only while
their byte totals fit `maximum_seed_bytes` and any finite host resource plan.
Python owned these retention decisions even though the selected native library
owns precision runtime policy.

## Decision

The native precision runtime now answers whether required bytes plus optional
seed-history bytes fit an inclusive maximum. It checks the sum without unsigned
overflow. Python supplies the byte totals and releases only optional auditor
histories when the selected library refuses retention.

The same query gates mandatory seed staging. A mandatory candidate snapshot
that exceeds its limit still raises `MemoryError`; an optional auditor snapshot
that does not fit is discarded, and the independent audit still runs cold.
Candidate and auditor histories remain separate.

## Invariants

- The query must exist on the selected native library before prepared-batch work.
- A failed optional-history admission cannot suppress or loosen the scientific
  audit.
- Candidate reconstruction retains priority over detached auditor histories.
- The byte query does not replace resource planning, seed identity checks,
  snapshot validation, or snapshot ownership.

## Evidence

The compiled native adapter and Python transport test exact-fit, one-byte-over,
zero-limit, and `uint64` boundary cases. Prepared-batch tests verify mandatory
staging refusal and that an auditor history is dropped after the byte limit
shrinks, while candidate restoration and the cold audit continue. The focused
precision execution and batch suites pass 125 tests.

## Consequences

Python still owns the snapshot lifecycle and aggregates required/optional byte
counts. The selected native runtime owns the fit decision for the byte caps.
Missing policy support fails before candidate fleet preparation rather than
selecting a competing Python fallback.

## Revisit when

Move snapshot lifecycle ownership only when native prepared owners can retain
candidate and independent auditor histories with the same identity, capacity,
and failure guarantees.

## References

- #2227, R4 precision/runtime-policy migration
- `python/generativeqc/_precision_batch.py`
- `src/runtime/precision_seed_lease.hpp`
