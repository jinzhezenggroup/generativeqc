# Decision: Account for CPU Direct r²SCAN-3c in the native host lease

Status: implemented
Date: 2026-12-01

## Problem

The bound scientific model has three owners: electronic KS, D4, and gCP.
The ordinary CPU Direct D4 inventory cannot account for the composite by
treating it as another dispersion label, because that omits retained gCP
state and its contribution to the independent correction budget.

## Decision

Use the same authenticated bound r²SCAN-3c catalog row and combined D4/gCP
inventory as CPU DF-J, but keep the Direct electronic layout in the existing
Direct fleet. The CLI expands that same spherical basis for its quote and
checks the prepared lease against the quote before exposing any result.
The restricted GGA cache contributes no capacity because r²SCAN evaluates
tau with the bounded AO tile. Native E/F remains independently capability
gated. Preliminary starts, packed ERIs, and second-order response are not
admitted by this inventory.

Python resource planning authenticates the complete v3 bound catalog manifest,
including the basis provenance checksum, for both native CPU paths. A method
label or electronic graph identity alone cannot authorize either lease. Keep
the Direct and fitted electronic predicates and quotes distinct; both requests
must name the same manifest as their combined correction inventory. A Direct
plan uses the caller's shared pool, or creates
a local pool when none was provided. Closing the local handle does not end
the shared ledger lease held by the native prepared batch. Do not treat a
matched plan as permission to replay without the native lease.

On CPU, Auto density fitting follows the backend and resolves to the same
FP64 DF-J inventory as explicit CPU fitting. Forward the original Auto policy
to preparation; sharing the capacity quote does not turn Auto into a Direct
fallback or decide the separate initial-guess policy.

## Invariants and evidence

Correction storage overlaps the electronic fleet lifetime. Hold it in the
retained portion of the native lease, enforce the separate equal-share
correction cap, and do not retry unleased when either cap is refused.
The named-catalog test checks ragged local, shared, and correction byte-short
failure without a published batch, and exact-cap E/F parity with unleased
execution. The CLI test checks public identities, exact admission, and no
output on byte-short failure for both Direct and fitted execution.
The Python lease test also checks movement and ragged warm replay after the
private pool handle has closed.
