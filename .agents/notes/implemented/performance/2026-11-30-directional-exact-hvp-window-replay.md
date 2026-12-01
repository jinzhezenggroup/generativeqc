# Decision: replay unscreened canonical J/K windows for standalone CUDA HVPs

Status: implemented
Date: 2026-11-30

## Problem and decision

The exact nuclear J/K owner refused standalone HVPs above 100,000 canonical
groups even when its directional integral work and device arena fit. Raising
the threshold would retain a larger set of expanded ordered descriptors,
and the certified dense-only omission path cannot supply a signed direction.

Keep the threshold for retained host schedules. When neither the ordered
route nor retained canonical windows can admit a standalone HVP, census the
same unscreened canonical windows without retaining their metadata. Rebuild
one admitted window at a time in the direction and density-response passes.
Use the same sorted orbit, primitive sharing and ordered reduction as the
retained path. Do not replace usable ordered schedules or change dense-only
admission. The work census charges primitive, projection and reduction work
across all windows. Drain copies before releasing temporary host metadata and
keep all partial sums private until the existing numerical gate passes.

## Qualification

RTX 5090, Slurm 12699: FP64 Direct PBE/30 H/STO-3G with 7,680 grid points
previously refused at the canonical source bound. The candidate completes the
entire HVP in 8.57 seconds with 17,551,890 exact primitive components (two
passes of 108,345 groups with 81 components each), 14 induced Fock actions,
and no numerical host fallback. The directional curvature differs from the
independently reconverged PySCF energy stencil by 1.68e-7 Ha/Bohr², below the
8e-7 gate. This is a new capability, not a speedup claim. The GPU replay
comparison is opt-in; default CI adds no GPU actions.
