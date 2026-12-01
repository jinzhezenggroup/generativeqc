# Decision: Size CUDA stationary-force tiles by their actual owners

Status: implemented
Date: 2026-11-30

## Problem

The public descriptor, compatibility planner, and CUDA source arena all
rejected point tiles above 4096 before checking the workload. For an explicit
force schedule this could make the identical point grid unselectable even when
its point buffers and bounded geometry scratch fit.

## Decision and invariants

Use the signed point extent of the downstream grid contraction. Continue to
quote all concurrent AO, point, and geometry storage, and retain the
compatibility scheduler's complete work and per-window budgets. Keep the
default candidates, the separate integral-task page limit, and all scientific
inputs unchanged. Only the requested point capacity changes.

The ordinary geometry launch is sized by worker lanes, which stride over the
tile. The optional phased Becke owner needs one lane per point, so its lane,
shared-memory, launch, and storage predicates still decide admission; a larger
tile does not enlarge those kernels' launch or scratch assumptions. It is not
safe to relax the phased lane checks together with the public tile bound.

## Evidence

Existing planner and compiled host checks exercise 8192-point admission,
signed overflow rejection, exact arena sizing, and a one-byte-short refusal
without increasing the number of CI cases. The manual GPU gate compares the
8192-point tile and its tail against the old tile schedule and an independent
PySCF moving-grid gradient on the same grid. It is not part of default CI.
