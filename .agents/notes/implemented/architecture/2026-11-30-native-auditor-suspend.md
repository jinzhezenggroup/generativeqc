# Decision: Native Independent-Auditor Seed Suspension

Status: implemented
Date: 2026-11-30

## Problem

The candidate already had a native capture-and-consume transaction, but a
successful independent-auditor capture still staged its numeric snapshot in the
native lease and later released the live batch through Python `PreparedBatch`
cleanup. A split capture/release path made ownership and replacement rollback
less explicit.

## Decision

Add a private native auditor-suspend entry point that stages one warm-enabled,
single-system auditor into its nonzero paired-history slot. It uses the paired
lease's existing candidate reserve and combined numeric-byte admission. Only
after capture succeeds does native code replace that auditor slot, destroy the
native batch, and clear the caller's handle. Candidate slot zero and every
auditor slot keep their own identity and snapshot.

Python still gates retention on native audit policy, derives scientific identity,
stages warm metadata, and accounts facade host scratch before entering the
transaction. Before candidate work, the selected warm-enabled pre-release
runtime must expose the auditor-suspend ABI; a missing symbol fails closed
rather than silently selecting an obsolete Python-managed capture path. The
native path is called only when the particular batch has no Python sidecars;
otherwise the bounded capture/close path remains because native consume cannot
release sidecars borrowing the batch. This sidecar lifetime fallback is
independent of ABI compatibility. A failed native capture leaves the prior
native slot and live batch unchanged, so optional history refusal does not fail
the successful audit. Context, resource-ledger, and facade-metadata cleanup
remain Python-owned.

## Rejected alternatives

- Reusing candidate `suspend_v1` would always capture slot zero and risk replacing
  candidate state with independent-auditor history.
- Calling native snapshot capture and then batch destruction from Python would
  preserve a cross-layer split between history replacement and batch release.
- Retiring the broader Python auditor controller is not justified: it still owns
  audit construction, role selection, identity facts, host budgeting, and
  metadata publication.

## Invariants

- Slot zero remains the candidate; only nonzero slots are accepted by the auditor
  suspend ABI.
- Each auditor replacement preserves its prior slot, all other slots, the
  candidate reserve, the source handle, and output receipt on failure.
- Native consume is used only with an exclusive batch and no live sidecars.
- Missing auditor-suspend ABI is a protocol error for warm-enabled selected
  runtimes, not a compatibility signal; sidecars alone select bounded fallback.
- The Python history metadata publishes only after native capture succeeds.

## Evidence

The isolated CPU build used `sccache 0.16.0`; CTest
`generativeqc_warm_seed_snapshot_tests` passed. It covers successful single-use
consumption, independent candidate/auditor identities and restore, exact
combined-capacity refusal, provider export failure, and old-slot preservation
during replacement. `test_precision_batch_native_suspend.py` passed 5/5,
`test_precision_batch.py` plus `test_native_precision_execution.py` passed
161/161, and the warm-seed snapshot/capacity plus native-suspend cohort passed
23 tests with 5 optional skips. The missing-ABI regression confirms fail-closed
preflight happens before candidate work while preserving its live batch and
both history slots. The focused CPU Python test verifies the production auditor
path consumes the native batch and reuses only its own retained history.

## Consequences

Hot independent-auditor snapshot replacement and batch destruction become one
native transaction. Python still owns nonnumeric metadata and surrounding
context/resource lifetime; this is a bounded ownership cutover, not a native
precision endpoint.

## Revisit when

The auditor's Python metadata, admission reservation, or context/resource
lifetime has an independently safe native owner; only then consider retiring
more of the Python controller.
