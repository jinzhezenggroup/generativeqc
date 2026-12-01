# Decision: Native Selected KS Graph Owns Its Default Functional

Status: proposed
Date: 2026-12-02

## Problem

After #3410, a standalone resource quote with a selected native catalog graph
and policy no longer resolves the offline named selector. Ordinary
`Calculator` construction still passed its authenticated graph to
`resolve_ks_options`, which rebuilt catalog-backed `FunctionalSpec` defaults
through the compiler's `functional(identifier)` table. This left a second
Python name-based authority on the normal native-selected construction path.

## Decision

When `resolve_ks_options` receives a selected native catalog graph and preserves
its named declaration, project the default semilocal model from the graph's
single `SemilocalXCPrimitive`. Treat a graph with zero or multiple semilocal
primitives as an invalid native catalog record; do not retry compiler lookup.

## Invariants

- Keep `resolve_ks_method` and compiler catalog projection for offline resolution.
- Keep pre-load validation for caller-supplied functionals and compositions.
- Keep dynamic Libxc discovery and old-library compatibility boundaries.
- Preserve the complete named MethodIR, correction role and correction identity;
  only the option's semilocal default comes from the authenticated graph.

## Evidence

On source base `34a4214feb4516967769039ef9074ae5ef0c9164`, `Calculator`
selected a native graph and then `resolve_ks_options` called
`_named_functional`, which invokes compiler `functional(identifier)` for a
catalog-backed declaration. The new effect test blocks `functional`,
`resolve_ks_method`, and `GridPolicy.resolve` for native PBE and B3LYP-D3
Calculator construction; it runs the PBE H2 energy endpoint and checks the D3
graph identity. The focused suite passed 11 tests with Ruff and formatting
checks clean.

For this Python-only proof, the retained CPU library was
`/data/jzzeng/gqc-2227-resume.5OdYco9i/r5-catalog-failure-control.GyHgLpQI/combined-cpu-build/libgenerativeqc.so.0.1.0`
(SHA-256 `786e2fe39fe92463b049bd300858b1a78c7723ebf9c5b788108978db0da4455e`).
Its configured source tree was a staged composition at HEAD
`e162f028b0c2b796b4f54c187c124041fcd6231f`, not an exact build of the source
base above. These receipts qualify the Python adapter against the available
native catalog ABI; they are not an exact-master installed-product claim.

## Revisit When

Revisit this projection if the native named graph contract stops guaranteeing
one semilocal primitive or if a future catalog record intentionally represents
a different option-level functional than its authenticated graph.
