# Decision: native CBS solver control receipt

Status: implemented
Date: 2026-12-02

## Problem

The selected native CBS convergence owner allocated observable budgets but
the Python workflow independently supplied defaults, merged caller tolerances,
applied physical caps and recomputed the unrestricted strict controls on
every invocation. The configured solver controls and published effective
ceilings must preserve their distinct meanings.

## Decision

Add a host-only native CBS solver-policy query which reuses the existing
allocation and returns both spin paths atomically. Preserve the standalone
public allocation query and ABI. The Python facade transports explicit
caller inputs and consumes the detached receipt; it does not rediscover a
library or calculate convergence policy during a spin change.

## Invariants

Preserve the previous strict defaults, relaxed budget ceilings, tighter
caller overrides, the 1e-11 canonical-reference density gate and 1e-7
physical CC residual gate. Preserve the strictly admitted unrestricted
controls and independent correlated-owner checks. A stopping receipt is
not a measured observable-error certificate. No solver algorithm, device
kernel, Hamiltonian, or basis changes.

## Evidence

The native-policy test suite compares both spin paths and reported limits
with the previous formula for strict/relaxed/custom/very-small allowances,
tests refusal atomicity, and checks that the facade consumes a modified
valid native receipt. Existing CBS endpoint and force validation remain
required. No new GPU or endpoint numerical run is claimed by this change.

## References

Issue #2227, R4.3; prior native allocation and correlated-convergence owner.
Agent: ChatGPT; model: GPT-6.2.
