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

The compiler planner uses the actual four-row footprint plus target launch and
shared-memory caps. The native executor checks the same footprint against the
executing device before selecting the cooperative kernel. The retained small
pair table, four-row kernel, two triangular sweeps, and generic fallback are
unchanged. This does not reserve opt-in shared memory or remove bounds on
global phased storage or complete force work. Widening the inline schedule
does not enable the default analytic phase schedule above its existing
neighbor-radius table domain; the explicit analytic option is unchanged.

At 240 and 300 atoms a four-row block needs 60,816 and 76,176 bytes,
respectively. Devices with 48 KiB default shared memory still refuse this
particular schedule at those shapes. Smaller adaptive strips or auto opt-in
shared memory would need separate launch, occupancy and endpoint evidence.

## Validation

The existing compiled device-cap contract covers a 144-atom block at exactly
36,240 bytes and at one byte short, replacing the historical 128-atom point.
Existing planner cases likewise exercise 144-atom admission and the 240-atom
fallback. The native configure-body digest remains in provenance but is not a
CI admission gate. No default test jobs, compiled cases or GPU work were added.

Offline Slurm job 12738 on RTX 5090 reused the geometry replay harness. The
144-atom, 67-point PBE0 probe selected cooperative blocks at all tested lane
budgets and matched the generic AO, moving-grid and partition contributions.
The 240-atom case retained the generic schedule. Both cases exercised a moved
geometry, tails, and unchanged pair-state work counts. This validates the
schedule and refusal, not full energy-and-force throughput.

See the [four-row design](2026-10-02-becke-row-tiled-cooperation.md) for the
shared layout and the invariant that each sweep visits every unordered pair.
