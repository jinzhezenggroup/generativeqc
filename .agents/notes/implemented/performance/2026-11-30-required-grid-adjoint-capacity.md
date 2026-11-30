# Decision: Budget required XC adjoints from the grid arena

Status: implemented
Date: 2026-11-30

## Problem

When the affine XC nuclear map is over budget, the dense restricted-spin
Hessian may require the factored plan for 65–96 AOs. This plan needs two
full-width AO cotangent panels and cannot drop them as optional replay storage.
The separate 512 MiB cap rejected grids that fit both the caller's XC arena and
the factored work bound.

## Decision

Let the narrow factored planner count its required panels against the shared
grid arena with the original affine-term bound. The planner quotes the actual
storage, not the allowance; the Hessian charges the resulting aligned arena to
the aggregate device lease before admitting optional storage. Do not change
wide-grid work or capacity policy, the optional replay cap, or the initial
attempt to use the affine plan.

## Evidence

For 24 He atoms with four uncontracted s functions each and a 32 × 10 × 12
quadrature (92,160 points), the required two FP64 cotangent panels alone occupy
540 MiB. In a matched incremental CUDA build on an RTX 5090 (Slurm 12636), the
old r²SCAN/DF Hessian refused the XC workspace; the same public request with the
fix and unchanged 4 GiB grid budget completed native preparation. The actual
XC arena used 1,186,749,048 bytes. The reproduction is manual, not a required
CI case.
