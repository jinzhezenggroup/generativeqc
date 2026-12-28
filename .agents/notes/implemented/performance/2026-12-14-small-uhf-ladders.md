# Decision: Choose UHF residual ladder by occupied-pair and virtual dimensions

Status: implemented
Date: 2026-12-14

## Problem
For small ladders launch and anchor costs can exceed savings from reducing
intermediate traffic. On a water cation the per-auxiliary residual stages
took 4.29 seconds versus 2.68 seconds for the earlier tiled calculation on
the same GPU, in an instrumented full focal energy and force request.

## Decision
Use generated auxiliary tiles for the primal when both virtual dimensions
are below 128 and all spin blocks have fewer than 32 distinct occupied
pairs. Use the generated workspace estimators and skip unused anchor storage.
Keep the batched adjoint and retain the larger-ladder policy outside this region.

## Invariants
Budget the actual selected kernels. Do not replace final double-precision
convergence certification with an approximate residual.

## Evidence
The 3530 test covers the dispatch boundaries. Measure both orders of paired
whole-request timings separately from profiling before deployment. These
cutoffs are an initial performance policy, not a change of electronic model.
