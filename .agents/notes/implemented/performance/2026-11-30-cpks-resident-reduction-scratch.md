# Decision: Reuse tensor scratch for the CUDA resident CPKS reduction

Status: implemented
Date: 2026-11-30

## Problem

The 8 MiB allowance for cached-matvec partials disabled column tiling once
the rotation dimension exceeded 16,384, regardless of whether the matrix
was already resident. It also reserved extra per-solve storage at smaller
dimensions even if the solve never used a resident operator.

## Decision

Use the existing generated-map tensor scratch for cached matvecs. It is dead
during the cached GMRES action, including the FP32-storage proposal, and can
be reclaimed by the physical operator and by reconstruction on the same
stream. Each tile needs one FP64 partial per row. Increase the column width
when the scratch or grid-Y limit cannot support 256-column tiles. Keep the
streaming matvec for small systems or when there is space for fewer than two
tiles. This requires no new allocation or additional Hessian lease.

The prepared-matrix admission and ownership rules are separate. Do not spend
the aggregate Hessian budget on partials before that decision, or substitute
the cached residual for the strict FP64 physical check. The latter is still
required before any response is published.

## Qualification

The existing native CPKS suite ran on an RTX 5090 (108 passed, one skipped).
An offline 264-AO diagonal case matched the independent response and weighted
density formula at 17,280 rotations, including with exactly the quoted
workspace. One byte less was rejected. The validation does not add tests or
workflows to default CI.

A paired complete fitted r²SCAN Hessian on 24 Ne atoms (264 AOs, 240
auxiliaries, 13,824 points) used the complete-matrix capacity policy from
#3332 and the master fitted-projection work and tile admission in both
arms. At 17,280 rotations, both arms published all 72 columns with 2,732
cached actions, 144 induced Fock actions and 72 physical checks. The full
endpoint took 52.18–52.23 s before the change and 50.19–50.20 s after it.
The largest Hessian entry difference was `2.0e-15 Ha/Bohr²`; two separately
reconverged energy curvatures agreed to `5.6e-6 Ha/Bohr²` or better. A
12,000-rotation control took 25.12 and 25.13 s with identical output.
