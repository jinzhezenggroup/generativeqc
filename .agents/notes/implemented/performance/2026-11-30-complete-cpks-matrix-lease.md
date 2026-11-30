# Decision: Lease the complete CUDA CPKS operator by available device capacity

Status: implemented
Date: 2026-11-30

## Problem

The FP64 complete transition projection checks its one-time grid and integral
work independently, but the dense Hessian imposed a separate 1 GiB matrix
ceiling even when the aggregate resource lease could pay for all owners. With
12,000 occupied–virtual rotations this rejected a 1,152,000,000-byte matrix
and kept resolving every Hessian column through physical GMRES.

## Decision

After mandatory consumers are funded, let a complete FP64 projection request
its matrix from available device bytes. Its arithmetic and complete-builder
scratch limits remain separate. If scratch is unavailable, return the matrix
allocation and use the original finite physical solve instead of attempting a
unit-rotation build whose work was never admitted for that matrix. The ordinary
unit-column and FP32 proposal caches keep their existing byte and amortization
gates. The optional factor and every column's strict physical residual check
retain their independent bounds.

## Evidence

Manual RTX 5090 qualification used a 20-atom, 220-AO / 200-auxiliary fitted
r²SCAN fixture with 23,040 grid points. Both variants published all 60 columns
without numerical host fallback. The candidate retained 1,152,000,000 operator
bytes, issued 120 induced Focks and passed 60 physical response checks; the
unchanged limit needed 2,420 induced Focks. End-to-end time was 31.35 s instead
of 59.37 s in the paired run, and the complete matrices differed by at most
`2.64e-11 Ha/Bohr²`. Two independent fourth-order energy curvatures agreed within
`1.93e-5 Ha/Bohr²` (gate `4e-5`); raw symmetry passed `2e-8`. No default CI
work was added.
