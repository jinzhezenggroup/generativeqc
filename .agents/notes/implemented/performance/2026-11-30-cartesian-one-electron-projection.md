# Decision: count and execute only the matching Cartesian H/S projection

Status: implemented
Date: 2026-11-30

## Problem and decision

Native one-electron Hessian admission counted and executed an AO-pair by
integral-component product even for normalized Cartesian monomials. For
canonical Cartesian ordering one pair can use only one generated component.
The structurally zero cross terms cost work and can exceed the unchanged
projection budget before a large Hessian prepares.

Select that single component by its local offset in a contiguous generated
block, reading the same normalization coefficient from the accepted AoBasis.
Validate the shape, monomial identities, and ordering before publishing the
schedule. Spherical expansions and noncontiguous component inventories keep
the general projection, and the integral primitive, projection, and arena
bounds still apply. The change does not alter the generated leaves or the
order of nonzero contributions.

## Validation

The existing host one-electron scheduler, owner-budget, and Hessian owner
tests passed. The existing independent CUDA probe now uses the same normalized
Cartesian projection as the native KS owner; no CI cases or jobs are added.

The existing CUDA probe completed 26 admission, independent s/p/d/f value and
derivative, and replay checks on RTX 5090 (Slurm 12626). In the same job a
matched incremental FP64 r²SCAN/DF control with 72 He atoms and 288 Cartesian
AOs prepared successfully at 55,240,704 projection terms per action. The old
schedule rejected 345,254,400 terms against the unchanged 268,435,456 limit.
These large runs stopped at preparation; they do not claim Hessian speedup.
