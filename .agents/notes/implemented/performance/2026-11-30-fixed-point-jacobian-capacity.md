# Decision: Fund the fixed XC Jacobian from the response lease

Status: implemented
Date: 2026-11-30

## Problem

The dense CUDA Hessian used the CPKS matrix allowance to choose a separate
16 or 32 MiB ceiling for the fixed-geometry semilocal XC Jacobian. Its actual
footprint scales with grid points and feature count, not CPKS matrix size.
For a sufficiently fine grid this sent every induced grid action through the
point program again despite unused grid and device capacity.

## Decision

After mandatory Hessian storage, the CPKS matrix, and retained response
integrals are accounted for, pass the remaining Hessian lease to the fixed
point cache. The induced-response owner still checks its device budget and
the grid layout checks the exact complete cache size against the grid budget.
Keep ordinary point evaluation on capacity refusal or optional allocation
failure. This does not change moving-grid Jacobian admission or per-action
work limits.

## Evidence

The matched r²SCAN/DF 4-He case has eight AOs and 92,160 grid points. Its
fixed XC cache adds 22,855,688 bytes, which the old 16 MiB cap refused. The
host quote admitted it at its exact grid capacity and skipped it with one
byte less, retaining the same baseline arena. Three paired RTX 5090 runs
(Slurm 12640) completed all 12 dense columns per call. The induced-grid
action count stayed at 40, with fixed Jacobian reuse instead of unconditional
point recomputation. Median complete endpoint time was 4.030 → 3.953 s and
the native response phase was 1.109 → 1.015 s; this is one manual fixture, not
a general throughput claim. The maximum raw A/B matrix difference was
1.13e-15 Ha/Bohr², and the independent PySCF energy finite-difference
curvature agreed within 4.91e-9 Ha/Bohr². No CI case was added.
