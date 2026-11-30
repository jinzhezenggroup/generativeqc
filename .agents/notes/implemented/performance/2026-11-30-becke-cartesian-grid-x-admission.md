# Decision: Admit Cartesian Becke weight sweeps along grid X

Status: implemented
Date: 2026-11-30

## Problem
The Cartesian partition sweep launched one block per point along grid X,
but used a 65,535-point routing ceiling. Larger grids abandoned the shared
column even when the row workspace, pair work and coordinate extent fit.

## Decision
Validate the actual grid-X extent. Preserve shared storage, workspace and
work gates and the scalar repair route. For up to eight atoms, instantiate
the same unpacked warp algebra with smaller shared arrays; larger valid
shapes retain the other existing specializations. Eight bounds only the
small array instance, not eligibility for the sweep.

## Evidence
FP64 Direct PBE full Hessians on RTX 5090 at 65,536 and 67,584 points admitted
the same 12 directions and 28 induced Fock actions for H4. Grid-X admission
replaced 9,984 and 10,296 partition launches, respectively, with 24 each.
With #3361's shared scalar fallback applied, the same admission change on an
asymmetric H12 system at 67,584 points took 1,332 to 72 launches, and three
untraced endpoint pairs had medians of 3.738 to 2.002 s (Slurm 12714).
All matrix comparisons agreed within 8e-16 Ha/Bohr², and independent explicit
quadrature PySCF direction curvatures agreed within 5e-9 Ha/Bohr².

On H4, routing into the 30-atom unpacked specialization alone was slower than
#3361's scalar path (1.338 vs 1.258 s medians, Slurm 12712). Selecting the
smaller shared-array instance brought median times within 1% of the scalar
baseline in the final paired check (Slurm 12716), while keeping the same
Cartesian work reduction. This distinction is why grid extent alone is not
a useful cost proxy. Validation ran offline with no added default CI cases.
