# Route small-atom, large-grid Becke columns through the tiled schedule

Status: implemented
Date: 2026-11-29

## Problem

Treutler level-3 grids for the profiled HORM samples exceed the batched
Cartesian column's 65,535-point limit with only 8–15 atoms. The tiled column
previously started at 33 atoms, leaving these grids on the per-action scaled
partition path. That path repeats pair traversal for every left coordinate.

## Decision and invariants

Admit the tiled column for 2–32 atoms above the batched point limit when resident
AO jets, Cartesian row capacity, the point-index limit and the geometry arena
allow it. The batched predicate retains its existing domain. The per-action
scaled partition still serves shapes that decline Cartesian column admission.

The shared tiled kernel uses one block per point and rounds the thread count
up to a full warp. Lanes above the atom count participate in the barriers.
The fixed 36-atom shared allocation fits in 48 KiB and its switch plane has
space for three derivative rows per atom even for two atoms. The separate
global prefix/exponent workspace applies only above 36 atoms. Consecutive
launches cover `[begin, begin + count)` with `count` clamped to the points
remaining. Row offsets and the repair queue use the absolute point index.
The queue spans the whole column and caps repairs at the smaller of the grid
extent and the repair pair budget divided by the cost of one point. A queue
overflow invalidates the private result through the existing status path.

## Evidence

The supplied Nsight Systems profile on one H100 used B3LYP/6-31G*, Direct FP64
and Treutler level 3. Baseline `partition_geometry` took 6.26 s across 58,800
launches for sample 946 (8 atoms, 99,366 points, 15% of GPU kernel time) and
111.8 s across 341,550 launches for sample 24151 (15 atoms, 168,634 points,
57% of GPU kernel time). That was 17.9 times the kernel time for 946.

The routing-only `proto-exp4.patch` was measured on top of separate admission
patches across 16 samples (8–15 atoms and 72–96 AOs). Complete Hessian endpoint
time dropped by 12–49% in that comparison.

| Sample | Baseline (s) | Prototype (s) |
| --- | ---: | ---: |
| 946 | 53.7 | 47.0 |
| 36160 | 92.2 | 50.5 |
| 24151 | 230.5 | 117.2 |

Raw Hessians agreed to within `2.0e-13 Eh/bohr^2`. Exact primitive components,
induced Fock actions and grid mixed contractions were identical. Agreement
with GPU4PySCF 1.9.0 was unchanged. These are measurements of the supplied
prototype build. Candidate profiler launch counts and repair usage were
unavailable for this change.

For `N` atoms and `P` points, the scheduled per-action column visits the
`P * binom(N, 2)` point-pair domain `3N` times. The tiled fast sweep visits it
once, with an additional `3N * binom(N, 2)` visits per repaired point. For 946 the
per-column counts are 66,773,952 baseline visits and 2,782,248 fast-sweep visits.
For 24151 they are 796,795,650 and 17,706,570. These counts are derived from
the schedules and exclude preparation. The reserved repair work is separately
charged by the planner and can exceed the work actually used.

The host planner regression checks default-budget admission across the point
limit and fallback when the optional arena space is unavailable. The native
parity case compares both tiles with scaled rows, forces a repair in the short
tail, and compares the selected derivatives with displaced Becke values.

## Revisit when

Recheck this decision if the batched point limit changes, if device resource
limits make the shared kernel unsuitable, or if production grids regularly
exhaust the repair budget. When qualifying a different schedule, retain
matched full-endpoint timings, launches, sweep and actual repair counts, and
the scaled-row and independent-reference gates.

## References

- `src/dft/cuda_grid_geometry.cu`
- `docs/maintainer/performance_engineering.md`
- HORM routing prototype `horm-work/codex/proto-exp4.patch` and its benchmark handoff.
