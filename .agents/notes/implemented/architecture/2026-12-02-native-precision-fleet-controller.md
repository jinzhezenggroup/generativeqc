# Decision: Native Precision Fleet Execution Control

Status: implemented
Date: 2026-12-02

## Problem

Prepared precision batches previously ran the candidate fleet and then let
Python choose each item's candidate retry, classification, audit, verification,
and result-selection sequence. A native scalar scheduler and native
candidate-action query did not transfer this fleet execution policy: Python
still owned the per-item production controller.

## Decision

The selected native library now starts one candidate-fleet callback, validates
every returned item status, and owns each item's complete bounded transition
sequence. Native code chooses the eligible strict FP64 retry, invokes candidate
classification, decides whether to release and audit, decides whether to run
replacement verification, and publishes the final result-source outcome and
event-progress receipt. Python callbacks execute only the requested backend
operation and return measured facts; Python checks the receipt and formats the
result.

The bridge consumes the checked native terminal receipt for each item before
running a subsequent item's first operation, or at controller return for the
trailing items. This bounds transient endpoint state to one session. Detached
outputs and budget diagnostics survive; discarded audits and callback
tracebacks do not become fleet-wide owners.

The candidate-status buffer is initialized to an invalid sentinel before the
callback. An omitted status therefore fails closed before any per-item work,
rather than looking like a successful default-zero status. Recoverable
per-item solve or audit exceptions stop that item's transitions and preserve
independent peers. Protocol violations, fatal callback errors, and cancellation
abort the controller rather than being reclassified as numerical failures.

The native fleet policy does not select arithmetic or broaden admission. The
existing precision policy still chooses strict/fast/auto and target budgets;
budget-Fock retry remains limited to numerical candidate failure. Each item
retains its independent audit seed slot. Strict batch mode still raises only
after independent items have been processed.

## R4 Policy Ownership Audit

- R4.4 progressive HF already has real native schedule support: the native
  controller orders source/target preparation, source execution, projection,
  target execution, cleanup, density retention, and physical audit. V2 also
  adopts and releases transferred native owners. Python callbacks perform the
  numerical operations but do not select transitions. Final HF verification
  uses the selected native library; missing protocol or native errors fail
  closed for bounded counters. Exact counts outside the `uint64` ABI retain an
  explicit Python path to avoid truncation.
- R4.5 built-in force-aware policies already use native `decide` and `verify`
  operations for exact supported types. Missing library/protocol and native
  errors fail closed. Deliberately customized policy/estimator/state/level
  types and counters outside the native integer domain retain their explicit
  Python behavior. This is the documented custom-policy compatibility
  exception, not an automatic fallback for native failures.
- Native candidate classification and observable comparison are already
  selected-library policy operations. The fleet controller owns their
  invocation order and uses their returned facts; this change does not duplicate
  their scientific criteria.

## Rejected Alternatives

- A native status-to-action query followed by a Python loop would leave retries,
  audit scheduling, verification, and result selection under Python ownership.
- Treating zero-initialized, unwritten candidate statuses as success would make
  incomplete callbacks silently admit scientific work.
- Routing missing native support or native errors through the custom-policy
  Python path would silently change the production policy owner.

## Invariants

- Exactly one candidate fleet is launched before native per-item transitions.
- Only numerical candidate failure with budget-Fock enabled permits strict
  fallback; all other candidate failures are preserved.
- Item event order is candidate-or-fallback, classify, optional release/audit,
  and optional verification. Event masks record attempted and completed work
  separately.
- Recoverable item failures do not suppress later independent items; fatal
  failures do not masquerade as item-local numerical failures.
- Native API callbacks and their state are borrowed synchronously and retain no
  Python/native owner beyond the call.

## Evidence

- `tests/python/test_native_precision_execution.py` compiles and exercises the
  production native adapter, covering retry/audit/verification ownership,
  result outcomes, per-item isolation, fatal propagation, and missing-status
  refusal.
- `tests/python/test_precision_batch.py` covers existing strict/fast/auto,
  budget-Fock, seed-history, audit, and per-item failure behavior, including
  detached audit lifetime and fatal callback protocol violations.
- The combined targeted run passed 164 tests. Ruff, clang-format, native API
  contract, runtime ownership, and `git diff --check` passed.

## Consequences

The native interface remains private and synchronous. Python retains solver
implementations, lease handling, seed-history storage, user-visible diagnostics,
and the explicit custom-policy/out-of-domain compatibility paths, while the
production transition policy is no longer duplicated in Python.

## References

- Issue #2227; prior R4 owner/lifecycle work in PRs #3387, #3390, #3392, and
  #3394.
