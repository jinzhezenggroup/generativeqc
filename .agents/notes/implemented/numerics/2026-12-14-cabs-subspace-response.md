# Decision: Differentiate the retained CABS subspace after projection

Status: implemented
Date: 2026-12-14

## Problem
Near linear dependence, forming a projected overlap as a difference of two
rounded matrices can move eigenvectors across a small spectral gap. The
derivative also depends on rotations into the discarded space at fixed rank.

## Decision
For complete OBS and a small or truncated CABS spectrum, solve the OBS
projection with compensated residuals and refine the small projected spectrum.
Propagate the same frame through the RHF and UHF adjoints. Accumulate the
overlap derivative symmetrically. Keep two words through subtraction in GEMM.

## Rejected alternatives
A full-rank inverse misses the retained/discarded coupling. Inverting tiny
discarded eigenvalues is unnecessary. Tightening the rank threshold changes
the energy model. Enabling full compensated contractions on every basis
penalizes well-conditioned cases.

## Invariants
Use the configured strict CABS cutoff and the original Fock skew check.
The retained/discarded denominator is the spectral gap. A change of rank
along a displacement requires separate review. Invariant rotations within
a degenerate retained manifold must not introduce an inverse zero gap.

## Evidence
The native 3531 test compares known two-level eigenvector derivatives and
Richardson differences for full and reduced rank. The 3529 CUDA test includes
cancellation against the existing destination and zero-beta overwrite.
These local checks do not certify molecular finite differences.

## Consequences
Sensitive cases need an extra overlap solve and a retained frame for forces.
Energy-only RHF calls release the saved frame after assembly.

## Revisit when
Reconsider the dispatch if measured production conditioning or response
timings change, or if a rank-adaptive smooth energy model is adopted.

## References
See tests/native/test_f12_3531.cpp and tests/native/test_f12_3529.cpp.

The [rotation-invariance decision](2026-12-14-cabs-rotation-invariance.md)
refines the treatment of rotations within the retained space.
