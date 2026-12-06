# Decision — Canonical GPU replay for an exact fitted correction

Status: implemented
Date: 2026-12-06

## Decision

During unbudgeted initial stationary preparation, the existing erf metric
response refusal can return before fitted values are materialized. The
partial erf owner retires before the exact replacement is built. The
admitted fitted full-range provider and its original capacity remain.

A cold restricted FP64 energy-and-force endpoint may retain the exact
positive-omega correction on GPU when the separate fitted J/K owner
was retained after that refusal. Admission uses at most 256 Cartesian
AOs, shells through d, a grid of at least 65,536 points and a complete
value-and-force capacity quote. It requires a shared canonical producer
with a complete screened layout. The original compact row inventory
determines where shared shell values are written and the component
producer supplies the other eligible buckets.

The quote includes the resident values, temporary inverse slot map,
consumer and preparation bounds, force reservation and runtime margin.
A short quote, allocation refusal or unavailable shared layout keeps
the streamed exact correction. Replay applies the original radial
operator at each density. The guard, canonical Schwarz predicate and
stationary force state remain authoritative. The new cache scope is
limited to the fitted-primary correction.

## Evidence

The original slot audit verifies the canonical layout, including its
write-once coverage and component-producer parity. A negative Direct
route check records one LR action per physical build. Each action has
at least one canonical LR recomputation region and no replay region.
The fitted-route tests cover response refusal, pinned
replay, and a qualifying cold energy-and-force replay workload against
the uncached exact control and explicit DF budget exclusion.

Paired cold-process endpoint qualification on NVIDIA GeForce RTX 5090
(SM120, CUDA 12.9.86, Release `libgenerativeqc.so`, 4 alternating fresh
processes per arm, `OMP_NUM_THREADS=1`, `wb97x-rks`, `def2-svp` /
`def2-universal-jkfit`, Treutler-3 grid, spherical through-d):

- Cyclohexanol (`C6H12O`, 19 atoms, 165 Cartesian AOs, 216,486 grid points):
  uncached median `32.765 s` -> cached median `7.439 s` (`4.4045x`),
  24 iterations / 24 physical Fock builds in both arms,
  `2,032,655,304` canonical values visited (`gpu_cached_values = 2,032,655,304`,
  `recurrence_evaluations = 0` vs `2,032,655,304` uncached),
  `|dE| = 5.684e-14 Eh`, `max|dF| = 4.729e-12 Eh/Bohr` vs uncached
  (both matching independent PySCF exact `wb97x` identically to `9.787e-05 Eh`
  and `6.582e-05 Eh/Bohr`), peak VRAM `8,984 -> 9,636 MiB`. Explicit
  `2 GiB` DF budget retained `recurrence_evaluations > 0` and zero replay.
- Octanol (`C8H18O`, 27 atoms, 225 Cartesian AOs, 303,570 grid points):
  uncached median `48.737 s` -> cached median `10.794 s` (`4.5154x`),
  24 iterations / 24 physical Fock builds in both arms,
  `3,743,630,376` canonical values visited (`gpu_cached_values = 3,743,630,376`,
  `recurrence_evaluations = 0` vs `3,743,630,376` uncached),
  `|dE| = 1.137e-13 Eh`, `max|dF| = 3.850e-13 Eh/Bohr` vs uncached,
  peak VRAM `9,302 -> 10,506 MiB`.

## References

#3520, #3572.
