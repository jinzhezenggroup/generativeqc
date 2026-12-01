# Decision: Retry dense Hessians after bounded Cartesian repair exhaustion

Status: implemented
Date: 2026-11-30

## Problem

The optional cached Cartesian column accelerates dense CUDA Hessians, but an
admitted column can exhaust its bounded queue for scaled Becke repairs. Such
an attempt cannot publish its partly assembled matrix.

## Decision

Recognize the device's explicit repair-exhausted flag in both eager and
deferred response paths. Drain the private attempt and retry once through
the existing per-action geometry path. Keep the same accepted SCF reference,
response convergence tolerances, and final authentication and matrix audits.
Only the terminal attempt contributes to the completion receipt; the work
counters still include attempted directions and contractions.

## Rejected alternatives

Reserving a repair slot for every grid point would make useful tiled columns
ineligible under their existing work budget. Polling the device after each
column would also add synchronization to successful deferred solves. The
whole-matrix retry adds no polling or arena allocation to the successful path.

## Invariants

- Never retry a CUDA fault or ordinary response nonconvergence.
- Never expose a matrix from the exhausted attempt.
- Each attempt keeps the existing geometry work admission and audit gates;
  the request executes at most two attempts.

## References

- PR #3371, review thread `4738197016`.
- `tests/python/test_wb97mv_hessian_failure_drain.py` checks ordered drain,
  publication, and recovery behavior under injected failures.
