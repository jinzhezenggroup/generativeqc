# Decision: Budget the AO width of the tiled Hessian XC grid

Status: implemented
Date: 2026-11-29

## Problem

The tiled FP64 wide grid already applies products to the runtime AO order,
but both the grid planner and its dense Hessian selector refused 257 AOs even
when the fixed and moving products fit their configured budgets.

## Decision

Use signed cuBLAS order representability and the existing checked semantic
work and byte plans for AO admission. Compute the tile and matrix scratch
sizes using checked byte products. Leave the lower wide-path crossover and
the supported functional, spin, and geometry domains unchanged. This does
not enlarge the separately bounded occupied operator seed or metric projection.

## Evidence

The existing host probe checks fixed and moving plans at 260 AOs, exact and
one-byte-short workspace, insufficient work, and an unrepresentable BLAS
order without allocating numeric arrays. An opt-in CUDA fixture at 260 AOs
compares the reference potential and moving response to independent Libxc
values and centered differences. This qualifies the grid action, not a
whole-molecule Hessian speedup. Routine CI does not run the large fixture.
