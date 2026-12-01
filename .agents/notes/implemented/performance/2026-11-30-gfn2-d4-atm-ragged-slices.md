# Decision: GFN2 D4 ATM slices belong to each ragged member

Status: implemented
Date: 2026-11-30

## Problem and decision

The old dispatch assigned one shared slice count from the smallest member. A
small peer could serialize a large member's ATM pair loop on a single SM. Use
the largest member only to size the rectangular grid. Derive the live slice
count of each member from its own validated atom span. Small members still
reduce directly; surplus blocks return before traversing pairs. Preserve the
grid-y and scratch-capacity fallback. No per-member offsets or scratch are
added: a split member needs no more partials than it has atom slots, and the
finish kernel reads only that member's partials in slice order. Do not flatten
the worklist into a second metadata allocation just to avoid inactive blocks;
revisit that tradeoff if a measured high-aspect-ratio fleet warrants it.

## Qualification

Matched replacement objects compiled via sccache/CUDA 12.9, same linked
library otherwise; not a full clean build. RTX 5090, Slurm jobs 12777 (native
ATM pair-list evaluation and gradient calls, including validation/publication)
and 12778 (single-molecule GFN2 force endpoints), in ABBA order. The fixture is
a 62-atom n-eicosane plus three-atom water, generated with RDKit seed 42831
and converged MMFF coordinates in bohr. ATM cutoff admits 29,565 and 1 triples,
unchanged across schedules. The live blocks change from 1/1 to 8/1, including
when water is first in the batch.

- Median complete ATM call pair: 14.347 to 2.486 ms with alkane first and
  14.348 to 2.447 ms with water first. The alkane-only control stays at
  2.445–2.446 ms, and the water-only control at 0.127–0.128 ms.
- Largest mixed baseline/candidate discrepancies: `5.5e-20 Ha` in ATM energy
  and `1.5e-19 Ha/bohr` in gradient. Central differences using recomputed
  coordination and a `1e-4 bohr` step match the largest-gradient coordinate of
  each member within `4.5e-14 Ha/bohr` (acceptance `2e-10 Ha/bohr`).
- Single-molecule full energy and force endpoints keep the same energy and
  17/11 SCC iterations; max force difference is `4.2e-17 Ha/bohr`. These are
  controls, not a claim of a public mixed-batch SCC speedup: the molecular
  facade is single-system only.

The timing, pair-list input and finite-difference qualification are offline;
there is no additional default CI work.
