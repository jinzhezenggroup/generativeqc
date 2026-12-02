# Decision: Keep CPU Stationary Forces in the Prepared Native Owner

Status: implemented
Date: 2026-12-02

## Problem

The public CPU force route could export the final SCF state and reconstruct
stationary derivatives in a separate Python controller when the prepared native
owner declined force admission. That split execution ownership from the native
item's capability, failure status, retained state, and source lifetimes.

## Decision

Public CPU DFT force requests use the prepared native batch endpoint. A prepared
item that lacks a qualified native force owner returns `NOT_IMPLEMENTED` for
that item before rebuilding its plan or running SCF; other items continue
through the same batch scheduler. A native execution error is terminal and does
not retry through Python. The private CPU compatibility consumer remains
available only for explicit diagnostics and component-parity tests.

Keep the existing PBE + VV10/rVV10 public force domain by admitting it in the
CPU Direct FP64 prepared owner. That owner already composes the semilocal,
nonlocal, and one-electron/ECP gradients. This does not admit fitted,
automatic point-program, or range-exchange variants through the PBE exception.

CUDA compatibility routing is unchanged: unqualified CUDA items may use the
existing lease-backed adapter, and mixed native/compatibility fleets continue to
use the selective-force entry point.

## Invariants

- Prepared native capability remains the authority; Python does not duplicate
  method, fitting, spin, ECP, or basis admission rules.
- The routing change preserves previously qualified public force domains and
  does not relax resource budgets. Unsupported CPU contexts fail closed.
- A refused CPU item does not prevent an admitted neighbor from completing or
  corrupt the last successful state used by a later replay.
- CUDA's selective routing and explicit compatibility adapter retain their
  existing behavior.

## Evidence

- Candidate native library SHA-256: `86b71990ac777b73c8ed85c1f4ebdd337797b1a46f59d17ab54981f7eddcdecf`.
- Candidate build identity: `b26a6b39108978483d3c754f189b2137974339d3cb28d0b18be77d543a3a1889`.
- Focused CPU stationary-route suite: 121 passed, 24 device-only skips.
- Mixed native CPU batch endpoint: 12 passed, including cold/warm/moved,
  independent force oracles, failure isolation, and recovery.
- Public route smoke: 3 passed; explicit ECP compatibility diagnostic parity:
  1 passed; mixed-RSH CI collection: 5 passed.
- A-only replay on #3400 head `0610a5787c779f68077349ad369a7dc6e6a03857`
  ran the changed route, mixed-force, ECP, mixed-RSH, and shard tests against
  the hash-verified composed CPU library: 735 passed, 22 CUDA-only skips, and
  four failures in the old ECP test that forced public routing back to Python
  by monkeypatching native eligibility. The test now invokes the retained
  diagnostic directly while forbidding the public controller; its four budget
  refusal/replay cases pass separately.
- The same focused A-only source replay on the updated #3400 head
  `6e16b200ba0702f7eaf8f57f621356de93becc36` passed 72 tests with 22
  CUDA-only skips, including the corrected ECP diagnostic and CPU mixed-force
  routes. It reuses the hash-verified composed CPU library above, not a fresh
  A-only native link.
- A fresh CPU build on the same stack passed the public PBE + VV10/rVV10
  force comparisons against independently reconverged finite-difference
  energies, including RKS, UKS, and ECP cases. The CUDA DF energy-only
  promise probe also passed without a device or a force allocation.
- Detailed logs and JUnit files are retained under the local
  `evidence/controller-retirement/` directory.

## Consequences

Supported CPU requests no longer perform Python stationary-force scheduling in
production. Unsupported contexts receive native per-item failure results rather
than an alternate derivative algorithm. Private diagnostic tests can still
exercise the compatibility implementation directly without making it a
production fallback.

## Revisit when

An additional CPU force domain has a qualified native source, capacity quote,
and independent complete-endpoint oracle. Admission should then be added to the
prepared owner rather than restoring Python fallback routing.

## References

- Issue #2227, CPU stationary force controller retirement.
