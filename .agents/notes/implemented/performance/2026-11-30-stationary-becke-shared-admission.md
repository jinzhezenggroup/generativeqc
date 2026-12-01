# Decision: Admit stationary cooperative Becke by shared memory

Status: implemented
Date: 2026-11-30

## Problem

The stationary force owner still used the historical 128-atom upper bound for
the four-row cooperative Becke schedule. At 144 atoms its largest strip needs
36,240 bytes, including block control, so the same block layout fits devices
with the usual 48 KiB default shared-memory limit. The fixed shape bound still
forced those owners to use generic point workers.

## Decision

The compiler planner chooses the widest triangular strip that fits, up to the
original four rows. The native executor verifies the quote against the
executing device and can narrow it further. The generated kernel uses the same
row count for both shared-memory layout and partition sweeps. Four-row layouts
remain unchanged when they fit; the full pair table for small systems stays
all-or-nothing. If one row or the launch does not fit, use generic point workers.

At 240 and 300 atoms, 48 KiB default shared memory admits three rows (45,712
bytes) and two rows (38,224 bytes), respectively. Narrower strips add barriers
but still visit each unordered pair once per sweep, in the same per-atom order.
No opt-in shared memory is required. Optional global phase storage and the
default analytic phase domain remain independently bounded.

## Validation

The existing compiled device-cap contract checks exact fit, a cap that narrows
the original strip, and a one-byte-short single-row refusal. Existing planner
cases exercise the 144-, 240- and 300-atom layouts. The native configure-body
digest remains in provenance but is not a CI admission gate. No default test
jobs, compiled cases or GPU work were added.

Offline Slurm jobs 12738 and 12741 on RTX 5090 reused the geometry replay
harness. Job 12738 verified the original four-row patch at 144 atoms. On the
adaptive patch, job 12741 passed the 240- and 300-atom, 67-point PBE0 cases at
all tested lane budgets. The cooperative AO, moving-grid and partition
contributions matched generic replay (`atol=2e-10`, `rtol=2e-12`), including
the moved geometry and tail blocks; the semantic pair-state counts were
unchanged. This qualifies geometry replay, not full energy-and-force
throughput.

See the [four-row design](2026-10-02-becke-row-tiled-cooperation.md) for the
shared layout and the invariant that each sweep visits every unordered pair.
