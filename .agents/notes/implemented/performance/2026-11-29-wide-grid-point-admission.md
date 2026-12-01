# Decision: Admit wide CUDA Hessian grid points by resource bounds

Status: implemented
Date: 2026-11-29

## Problem

The stationary Hessian owner and the wide Cartesian XC layout both rejected
grids above 98,304 points before consulting existing resource bounds. The
contracted point products and checked adjoint layout already account for the
selected grid's byte and arithmetic costs.

## Decision

Use the existing byte and affine-work budgets, with the signed point dimension
required by the retained BLAS product as a representation bound. Do not change
the wide route's functional, AO or atom domains, the geometry owner's separate
work policy, or its optional bounded fallbacks. No tile or scalar rule changes.

## Evidence

The host native contract admits a wide moving-grid plan above 100,000 points
with sufficient capacity and rejects insufficient byte/work budgets. The
fixed-grid GPU regression repeats the same quadrature with split weights and
compares the potential to independent Libxc and both response paths to the
equivalent smaller grid. This qualifies the grid owner and plan; it is not a
complete molecular Hessian performance claim.
