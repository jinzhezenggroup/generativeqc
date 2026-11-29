# Decision: Size CUDA KS fast paths by their allocations and launches

Status: implemented
Date: 2026-11-29

## Problem

The H100 water scaling trace for #3170 found two independent cliffs. PBE and
r²SCAN Direct used incremental J at 96 atoms and none at 144. The 144-atom
def2-SVP system has 1,152 public AOs: its atom count alone excluded it. The
same geometry also exceeded the cooperative Becke kernel's atom limit. The
native force owner incorrectly applied that limit to the separate global-memory
phase panels, causing the stationary force geometry kernel to take about
104–106 seconds over 1,580 launches for both Direct and fitted endpoints.

## Decision

- Retain the minimum-size crossovers and exact FP64 cold-solve admission.
  Price the optional anchor from the actual typed arena layouts. Limit it to
  one sixteenth of the observed free memory remaining after the known ordinary
  SCF/XC arenas; the remainder leaves room for solver/force work and concurrent
  owners. If the combined allocation races with another owner and fails with
  device OOM, retry the ordinary arena once. This is not a public capacity
  lease, and neither explicit opt-in nor a driver/host-bookkeeping fault is
  silently downgraded.
- Quote the native stationary phase panels separately from the cooperative
  fallback's launch shape. Admit them only with full tile lanes, cached center
  geometry, checked bytes, and legal device launch extents. When the inline
  cooperative block is unavailable, the AO producer uses a fixed shared AO
  panel instead of borrowing that block's pair storage. Newly admitted phase
  owners default to retaining each unordered pair once, rather than the
  analytic schedule's repeated ordered pair evaluations. The independent
  automatic force-tile rule does not use the cooperative atom limit either.
  Keep the existing bounded force path and automatic tile retry.

## Invariants and follow-up

Incremental J/K proposes Focks; it does not replace the full-density energy
pair or canonical closure. The phased path differentiates the same partition;
large owners use its ordinary logarithmic products, not the fixed-extent
binary-scaled or cooperative kernels. Do not extend those compiled schedules
by merely increasing an atom limit. The allocation and launch checks are
independent; a legal launch shape alone does not justify retaining quadratic
storage.

The Hückel work-budget skip at 240 atoms, fitted mixed-precision proposals,
and the range-separated/nonlocal endpoints have different costs and acceptance
contracts. This decision does not qualify changes to them or claim a fleet-wide
speedup. Revisit the Hückel budget only with complete SCF work/timing and an
initialization policy that keeps bounded memory and setup work.

## Evidence

A source-generated PBE geometry probe on one Slurm RTX 5090 tested 144 atoms
and 64 points. The retained-pair route reproduced all bounded force channels
exactly and evaluated 658,944 pair states versus 1,317,888 for the bounded
serial route. The explicit analytic route differed by `2.22e-17` or less but
evaluated 2,635,776 states. These are geometry-only comparisons, not complete
endpoint wall times.

## References

- Scaling investigation: jinzhezenggroup/generativeqc#3170; frozen runs and
  kernel census: jinzhezenggroup/generativeqc#3173.
- Executable policy, phase-capacity/launch failure and independent directional
  force checks: `tests/python/test_ks_incremental_default_policy.py`,
  `tests/python/test_ks_tile_policy.py`, and
  `tests/python/test_native_stationary_phased_budget.py`.
