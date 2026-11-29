# Decision: use the native catalog for split-hybrid Hessian identity

Status: implemented
Date: 2026-11-29

## Problem

The CUDA Hessian admission check for M06-2X and MN15 consulted the Python method
compiler to re-resolve an already constructed method graph. This method lookup
ran before checking whether the linked library even exposed the corresponding
Hessian domain.

## Decision

Check the linked Hessian domain first. For a linked M06-2X or MN15 domain, use
the selected CUDA KS catalog's canonical identity and spin to authenticate the
provided graph. Preserve Python resolution only for compatibility libraries
that have neither catalog lookup ABI. A selected catalog miss or malformed
binding is final and never retries through the compiler.

## Rejected alternatives

Calling the general named-model resolver would reconstruct a Python `MethodIR`
and therefore retain the compiler dependency this cutover removes. Querying the
catalog before confirming the Hessian domain would do unnecessary work for
methods that cannot enter this native execution path.

## Invariants

- The linked native Hessian domain and catalog identity must both match before
  authorizing the CUDA split-hybrid route.
- Catalog lookup is metadata-only and does not initialize a CUDA context.
- Older libraries without the lookup ABI retain the established resolver;
  selected-catalog errors never fall through.

## Evidence

Focused tests exercise native M06-2X/MN15 identity parity, final catalog misses,
the legacy ABI boundary, and unlinked-domain short-circuiting.

## Revisit when

Move the identity-only query to a shared public adapter if another native
consumer needs the same binding without importing `generativeqc_compiler`.

## References

- Issue #2227 R5
