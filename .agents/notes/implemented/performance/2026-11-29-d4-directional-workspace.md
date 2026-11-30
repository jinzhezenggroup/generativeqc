# Decision: Admit D4 directional Hessians by workspace and index range

Status: implemented
Date: 2026-11-29

## Problem

The directional EEQ pullback stored 257 LU pivot indices in a local array.
That imposed a 256-atom cutoff on the fixed-charge and complete D4 Hessian
action as well as the stationary CUDA Hessian owner.

## Decision

Use one augmented vector from the existing caller-owned workspace for pivots.
Each native integer index is represented exactly as a double, so the existing
double arena needs neither a typed alias nor a separate allocation. The
factorization, number of solves, hard-cutoff policy, and all-or-nothing output
are unchanged. The combined arena still checks representability and budget;
the reference-weight indexing range is unchanged. This does not promote a
new large-molecule D4 schedule or lift unrelated Hessian owner prerequisites.

## Evidence

The CUDA EEQ native test checks a 258-atom PBE/ATM directional response against
the CPU for every coordinate and against dftd4 3.7.0 analytic gradients and
centered gradient differences at both ends of the atom range. The independent
directions use steps of 1e-4 and 5e-5 bohr, agreeing within 3.5e-13 in the
fixture. Reducing scratch capacity by one double rejects the call without
touching either output. The small existing reference and ragged cases remain.
