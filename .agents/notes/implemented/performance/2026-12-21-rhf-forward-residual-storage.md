# Reuse RHF forward residual and anchor storage

Implemented on 2026-12-21.

## Decision

Each hoisted exact RHF residual finishes with four device buffers holding the
next possible anchor. After the core and finite check complete, exchange the
owners of T1, packed tau, Y and H with the reserved anchor buffers. The next
evaluation overwrites the former anchor storage. An exact evaluation invalidates
the previous anchor at entry so a failed refresh or scalar-Q fallback cannot
publish stale data. The existing shape and budget checks still govern admission.

In a delta trial the upper-pair pack reads tau and subtracts the exact anchor
in FP64 before the existing cast. This avoids staging a second packed FP64
tensor in device memory. Y and H start from complete copies of the anchor, so
only warm and exact evaluations need their initial zero fills. The anchor stays
immutable across trials. Swapping Y and H on the delta path would destroy that
invariant.

The host reuses both residual vectors within the solve. Each evaluation fully
overwrites them before pair additions. When DIIS is full the oldest step and
state supply storage for the next complete pair. From this point the iteration
always appends a pair, including after overshoot rescue clears the history.
Release the history before triples and response.

## Work and qualification

For P = O(O + 1)/2, each saved anchor avoids four device copies with a combined
payload of 8(OV + 2PV² + PO²) bytes. A delta trial avoids 8P(V² + O²) bytes of
zero fills and a packed FP64 write and read totaling 16PV² bytes. No contraction
count, tile size, convergence threshold or final FP64 evaluation changes.

The native 3530 tiny-step test compares multiple trials with exact FP64
residuals, changes the anchor and checks release behavior. Performance and
rollout still require complete same-device focal qualification, including
scientific parity, finite differences, stability flags, timing and memory.
