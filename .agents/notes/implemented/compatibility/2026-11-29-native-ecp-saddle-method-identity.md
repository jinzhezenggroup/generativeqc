# Decision: use the native KS catalog for ECP saddle method identity

Status: implemented
Date: 2026-11-29

## Problem

The qualified CPU ECP molecular-saddle gate imports the compiler method
resolver only to materialize the identity of its fixed built-in
B3LYP-D3(BJ) RKS requirement. The selected native KS catalog already publishes
the exact selector identity.

## Decision

Query the selected CPU library's named KS catalog for
`b3lyp-d3(bj)-rks` and compare its published identity directly with the
Calculator's method graph. Do not construct a second compiler graph for this
check. If neither lookup ABI is present, retain the previous compiler-resolved
identity as a compatibility fallback. Once a lookup ABI is advertised, a
catalog miss or malformed result is authoritative and fails closed.

## Invariants

- The identity query uses the Calculator's already-selected library and CPU
  backend; it never discovers another library or initializes a GPU.
- ECP family, radial terms, representation, damping, warm-start, and step-size
  admission remain unchanged.
- Catalog rejection cannot fall back to the Python compiler resolver.
- Legacy libraries without either lookup ABI retain the prior identity check.

## Evidence

Focused tests cover native identity parity, catalog miss/failure behavior, and
the admitted ECP-saddle gate with compiler resolution disabled.

## Revisit when

The native KS catalog changes its selector identity ABI or the qualified
ECP-saddle method changes.
