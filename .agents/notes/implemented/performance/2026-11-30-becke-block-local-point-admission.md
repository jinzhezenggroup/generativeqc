# Decision: Admit block-local Becke partitioning by its scratch requirement

Status: implemented
Date: 2026-11-30

## Problem
The moving-grid Becke fallback sent grids larger than 16,384 points (65,535
with an acceptance mask) through global scratch in 1,024-point dispatches.
The block-local alternative does not allocate scratch as a function of the
grid size, so these cutoffs forced additional dispatches despite capacity.

## Decision
Keep the existing per-block shared-memory budget, grid-stride launch, and
explicit point-tile control. Use the block-local path whenever that scratch
fits and the default tile policy is selected, after the existing point-pair,
AO-work, and workspace admission. Keep global tiling for shapes that cannot
fit or explicitly request a different tile. No geometry algebra or buffer
layouts change.

## Evidence
For a complete FP64 Direct PBE HVP on H4, RTX 5090 (Slurm 12708/12710),
18,432 and 67,584 quadrature points kept the same 13 mixed actions and the
same point-pair extents. The measured mixed partition launches fell from 234
and 858, respectively, to 13 each, with 9,216 shared bytes per block. The
five paired untraced endpoint medians were 0.746/0.737 and 1.068/1.019 s
(base/candidate); these are fixture results, not a broad timing claim.
HVP vectors were identical and direction curvatures agreed with independent
explicit-grid PySCF energy differences to within 4.9e-9 Ha/Bohr². The
existing native geometry suite passed 62 tests offline (Slurm 12706).

## Revisit when
If larger qualified workloads show scheduling or watchdog concerns, bound
the work per launch directly without using molecular grid size as a proxy
for block scratch or relaxing the endpoint work budget.
