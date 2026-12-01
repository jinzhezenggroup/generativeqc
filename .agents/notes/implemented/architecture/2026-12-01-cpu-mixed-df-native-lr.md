# Decision: Keep the CPU mixed-DF LR correction with its prepared owner

Status: implemented
Date: 2026-12-01

## Problem

For strict-FP64 CPU KS with a fitted full-range primary and exact LR
correction, the compatibility force path traversed AO quartets in Python,
built exchange cotangents there, and staged generated erf derivative calls.

## Decision

The prepared KS response now computes the exact-LR correction from the live,
token-authenticated density and composes it with the existing fitted primary.
The native source folds the eight equivalent ordered AO cotangents into one
canonical quartet page and calls the already packaged CPU erf derivative leaf.
It does not add a second SR traversal or replace full RI-K.

The authenticated resolved exchange coefficient already includes the spin
convention and the physical long-minus-short factor. Its density pairing is
same-spin only; the shared mixed-source composer splits the correction into
physical SR and LR outputs.

The snapshot ABI has separate compact-publication and LR-page byte leases. The
LR receipt reports peak owned numeric bytes, canonical quartets, primitive
records and recurrence calls. If the exact native provider is unavailable,
the existing bounded Python compatibility route remains available. Stale
tokens, failed recurrence, invalid numbers and exhausted budgets fail closed
and do not publish partial outputs or receipts.

## Invariants

- The capability remains limited to strict-FP64 CPU, full-range fitted primary,
  exact LR, supported packaged range-force basis/work domain, and no ECP.
- Full RI-K and CUDA keep their existing derivative providers.
- The source uses authenticated D only; it does not re-resolve a method name or
  change the energy/Fock operator.
- The range-page quote comes from the existing CPU force inventory block; it is
  separate from the fitted-primary compact-publication budget.

## Evidence

The focused regression compares the native route with the retained compatibility
route, exercises exact and one-byte-short LR/publication leases, and verifies
that stale-token refusal leaves output and receipts unchanged. Existing mixed
DF force tests continue to provide independently reconverged energy checks.

## Revisit when

Revisit only if a separately qualified full-RI-K CPU LR derivative provider is
added, the packaged erf derivative capability changes, or the CPU force
inventory changes its LR storage contract.
