# Decision: Admit the frozen DF Hessian sweep by work and bytes

Status: implemented
Date: 2026-11-29

## Problem

The optional contracted Cartesian s/p DF Hessian sweep rejected any atom,
orbital-shell or auxiliary-shell extent above 4,096, irrespective of the
actual number of records and the available scratch. It also constructed the
orbital pair inventory before discovering that the device jets did not fit.

## Decision

Count s/s, s/p and p/p pairs and their exact, padded device layout before
materializing pair records. Admit by caller scratch bytes and independent
three-center and triangular metric source-group bounds. The existing
16 Mi-group three-center ceiling is unchanged; the same ceiling now bounds
metric work explicitly instead of being implied by the auxiliary-shell cap.
Bound the actual flattened fold keys, generated unsigned jet offsets and
dense output byte products. The dense output storage still belongs to the
caller; it is not charged again to the sweep arena.

## Invariants

The same full-range three-primitive s/p leaves, source ordering, signs and
window size are used. The live consumer still authenticates the source and
its CUDA stream. Refusal before submission leaves outputs untouched and
permits the existing raw replay; a submitted device fault is not permission
to replay into partly written tables.

## Evidence

The existing native host probe checks 4,097 atoms and each shell axis,
exact/one-byte-short scratch, each source-group ceiling, flattened key and
generated jet overflow, and dense output overflow without allocating any
large numeric storage. The existing fitted-source oracle still checks all
three tables against independently qualified per-column derivatives. With
`GENERATIVEQC_LARGE_CAPACITY_TESTS=1`, it also relabels one active center to
index 4,096 and checks the resulting columns and an inactive destination.
The relabel preserves the two-shell topology (six three-center and three
metric source groups); it is a capacity/accuracy check, not a full large
Hessian endpoint speedup claim. Routine CI does not allocate the large table.
