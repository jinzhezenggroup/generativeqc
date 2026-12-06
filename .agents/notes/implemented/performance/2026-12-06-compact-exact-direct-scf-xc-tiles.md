# Decision — Compact exact Direct SCF XC tiles

Status: implemented
Date: 2026-12-06

## Decision

Reuse the compact gradient SCF tile selection for restricted all-electron
FP64 exact Direct with spherical shells through d and automatic resource
selection. Gradient-dependent XC without a kinetic-energy-density
term uses the selector for 65,536 to 1,048,576 points and at most 128
public AOs. The public width bounds the active AO union in each tile.
The device must support the existing full-rate FP64 matrix policy.

Observe free bytes at preparation. Keep 1 GiB plus two four-jet FP64 AO
windows at the selected width. Choose 4096, then 2048, then 1024 according
to that observation. An allocation error retires the partial owner before
a bounded smaller retry. Larger Direct workloads retain their 1024-point
local SCF schedule. The force owner selects its tile independently.
Explicit resource plans and caller-selected tiles retain their schedules.

## Evidence

The host policy exercises both headroom boundaries and the AO and grid
limits. Matched cold energy-and-force controls exercise the compact Direct
owner on both grid levels. See the implementing PR for the result and
resource checks.

## References

#3521, #3522 and [the fitted tile decision](2026-12-03-compact-fitted-scf-xc-tiles.md).
