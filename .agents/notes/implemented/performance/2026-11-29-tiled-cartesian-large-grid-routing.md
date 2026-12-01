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

The original 65,535-point batched limit described above predates #3363. Now
that batched rows can launch the full eligible grid along grid X, 65,535 is
only the tiled selection threshold and shared tile extent. Prefer an admitted
tiled column to keep repairs bounded across point ranges; retain the batched
route whenever the optional tiled workspace does not fit and the shape is
eligible. Selecting either route does not change the accepted partition values.

## Evidence

The supplied Nsight Systems profile on one H100 used B3LYP/6-31G*, Direct FP64
and Treutler level 3. Baseline `partition_geometry` took 6.26 s across 58,800
launches for sample 946 (8 atoms, 99,366 points, 15% of GPU kernel time) and
111.8 s across 341,550 launches for sample 24151 (15 atoms, 168,634 points,
57% of GPU kernel time). That was 17.9 times the kernel time for 946.

Branch measurements used one H100 80GB, warm complete endpoints (fresh SCF plus
Hessian), and paired fresh processes in alternating order. They compare this change
(`8840ac523`) with its base `5ed5fd4b5`:

| Case (base admits it) | Base warm (s) | This change warm (s) |
| --- | ---: | ---: |
| 8 waters, 24 atoms, 6-31G Cartesian, PBE, 16×12×18 grid (82,944 points), wide route | 413.0–413.5 | 36.0–36.4 |
| 3 waters, 9 atoms, STO-3G, PBE or B3LYP, Treutler 3 (101,096 points) | 14.76–14.86 | 14.78–14.87 |

Both cases ran three repetitions. The raw Hessians differ by at most
`1.9e-15 Eh/bohr^2` (8 waters) and `9e-15` (3 waters). Exact primitive
components, induced Fock actions and grid mixed contractions are identical. The
3-water case has no measurable change; its receipt does not show which partition
route it used.

On the 16 HORM molecules (8–15 atoms, 72–96 AOs, B3LYP/6-31G* spherical, Direct
FP64, Treutler 3, explicit wide lease), the base refuses admission. The
measurement therefore stacks this change on the admission change `330c6ca10`
and compares the two. Endpoint time drops by 12–49% across the 16 molecules. For
example, 946 goes from 53.78 to 47.24 s, 36160 from 92.08 to 50.60 s, and 24151
from 231.30 to 117.48 s. The raw matrices agree within `2.4e-13 Eh/bohr^2`, and
the same three work counters are identical.

Re-measured at master `bf0b29d30`:

- The 8-water case takes 36.3–36.4 s warm with this change. Unmodified master took
  415.6–416.5 s at `59f845ab8`, which already includes every commit that
  touches the grid geometry here.
- On the 16 HORM molecules, stacked on the admission change, the range drops
  from 53.7–228.8 s to 47.0–137.3 s. 946 goes from 53.6–53.7 to 47.0–47.1 s, and
  24151 from 228.8–229.5 to 115.7–116.2 s.
- Raw Hessians agree within `2.6e-13 Eh/bohr^2`, with identical work counters.

The open block-local partition change (#3361) removes the point cutoffs from
the per-action fallback that this change bypasses. With only that change,
stacked the same way, 946 takes 47.4 s and 24151 takes 119.8–119.9 s, and the
8-water case takes 49.4–49.5 s. With both changes, these shapes take the tiled
route, and the times match this change alone (47.1 s and 116.3–116.4 s). The two
changes are compatible. This route stays faster for these shapes: by about 3% on
24151 and 26% on the 8-water case.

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
- The HORM measurements above stack this change on the separate wide-lease admission change for 65–96 AO dense Hessians.
