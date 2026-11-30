# Decision: size wide Becke Cartesian blocks by shared memory

Status: implemented
Date: 2026-11-29

## Problem

The wide moving-grid Hessian route refused more than 96 atoms even when
its point tiles and XC adjoint fit. That number sized the linear arrays in
the Becke CUDA blocks; it was not a numerical or total-work bound.

## Decision

Allocate the radial jets, atom products, and exponents of each global-scratch
block from dynamic shared memory. Size the weight-fold reduction the same way.
Keep the quadratic prefix/switch panels in the bounded global point tile and
retain the original statically sized short paths. Derive repair concurrency
from its per-lane scratch, capped at the existing four lanes. Separately check
the reference-only partition's quadratic storage so it can fall back to the
scalar point tiles when it no longer fits.

## Invariants

Keep launches within the default per-block limit without device opt-in. Keep
the existing workspace, pair-visit, repair, and XC adjoint budgets and
transactional refusal behavior. Removing a shape gate does not guarantee
every larger molecular grid is admitted or benefits from the layout.

## Evidence

The existing host probe checks the 97-atom cartesian tile and the scalar
fallback when only its workspace fits. It also checks that the wide XC
planner still requires an adjoint. The opt-in native geometry fixture tests
97-atom tiled and folded derivatives on RTX 5090 against scaled scalar CUDA
and an independent long-double displaced Becke partition. These probes do
not establish a complete Hessian speedup. Both 97-atom paths reported zero
errors under Compute Sanitizer memcheck. A separate 97-center / 100-AO /
4,109-point grid with padded centers isolates the fixed-grid planner: its
PBE and r²SCAN wide responses match ordinary CUDA and displaced Libxc.
Do not enable the new GPU cases in default CI.
