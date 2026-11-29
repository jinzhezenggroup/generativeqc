# Decision: Apply Standard CUDA KS stopping on explicit grids

Status: implemented
Date: 2026-11-29

## Problem

On `b40c2e36a`, changing the grid could replace the energy and physical
MO-gradient candidate test with the stricter AO residual and density-change
test for the same functional and numerical controls.

The motivating pilot observations report 15–33 Fock builds for PBE/def2-SVP
on Treutler XC level 5, with final AO residuals near `1e-10`, and about 15
builds on the default grid. WB97M-V/def2-TZVPD with Treutler XC level 4 and
VV10 level 3 took 37–46 builds, compared with about 10 in GPU4PySCF. These
measurements predate this change. A same-grid, same-build A/B can isolate
the effect of stopping from the effect of quadrature.

## Decision

Admit the same complete CUDA KS compositions to Standard stopping on any
supported grid, including independent XC and VV10 grids. The eligible owner
still needs the existing precision, spin, provider, resource and fresh
full-target history conditions. The strict environment setting, tighter E/D
requests and the full-range physical-reference exception still apply. Each
stopping policy uses its established final-state acceptance conditions.

Automatic optional AO early probes retain the default XC grid qualification
and their existing composition and execution guards. The optional probe can
validate an otherwise unconverged strict candidate under its own AO limits.
Standard orbital candidates invoke the mandatory resident proof after
passing the orbital gate, including when `GENERATIVEQC_KS_EARLY_FINAL_PROBE=0`.
The M06-2X default-grid force failure concerns the grid observable. The
complete M06-2X model has separate same-grid solver qualification and remains
outside the automatic optional AO probe composition set.

Grid-qualified mixed-source screening, incremental J/K proposal admission,
VV10 seed and frozen-potential proposal settings, and the resident export
selection for incremental states retain their previous domains. CPU KS has
no corresponding grid-specific Standard stopping admission.

## Revisit when

- A same-grid Standard versus `GENERATIVEQC_CUDA_KS_CONVERGENCE=strict` A/B
  shows repeatable canonical proof rejection, stalls, or energy or force
  errors against an independent tight reference. Retain cold/warm endpoint
  work counts, both grid identities, source identity, and rejection details.
- A separate same-grid qualification supports extending a grid-qualified
  proposal or optional early-probe optimization.
- A consumer needs stronger observable repeatability. Check its tolerance
  and strict-policy selection using an independent same-grid reference.

## References

- [Original Standard stopping decision](2026-11-11-ks-default-orbital-stopping.md),
  whose grid admission this decision supersedes.
- [Explicit-grid CUDA qualification](../../../../tests/python/test_ks_grid_convergence_cuda.py).
