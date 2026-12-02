# Tile the ordered moving-grid AO adjoints across points and right directions

Status: implemented
Date: 2026-12-02

## Problem

On the combined H100 HORM 6482 profile (9d0b83c23 + #3450 + #3445 +
#3446), the CPKS and moving-grid interval takes 6.56 s. The eight varying
AO-adjoint kernels account for about 3.3–3.4 s. Their 324 launches per
family are consistent with nine four-column waves and 36 point tiles.
The wave launcher sets grid.y to the number of right directions. Its
individual thread blocks still read AO inputs for one right direction,
including the reference AO jets shared by all rights, and repeatedly
address the two orientations of each density matrix.

## Decision

Keep the four-column lease and all existing admission and retry paths.
For affine batched tiles with at least two active rights and complete
32-AO output tiles, each 128-thread block covers 32 output AOs, two
points and two right directions. It advances in 16-AO inner tiles.
Stage both density orientations for coalesced loads and stage point AO
operands once per needed lane. Invariant planes are shared across both
lanes. The tile can also reuse the already rounded (coefficient times
weight) times AO factor across its 32 output AOs whenever the source
term multiplies the AO before the matrix.

A block-uniform dispatch folds the four directional outputs into one
launch. The three smaller mixed outputs share one launch and the
16-sum output has its own launch so its register and shared storage
requirements are independent. The three groups allocate 11.25, 27.75
and 30.75 KiB of shared memory per block. There is no extra global
workspace, panel staging or copy. One-short leases still narrow the
wave or stream a column and reuse the pre-existing charges. Partial
AO tiles, a one-right tail, and the fused path use the prior schedule.
The compiler proves the weighted point/AO contraction shape and
emits the schedule from the incumbent affine IR. CMake generates the
header and tracks the new emitter with the codegen dependency file.

## Rejected alternatives

- Raising the outer lease width alone leaves block-level AO traffic
  replicated across right directions and enlarges retained right slots.
- Factoring all point weights out of ordinary FP64 GEMMs or combining
  the two density orientations changes the multiplication and sum
  rounding of the current affine route. Keep the mixed-XC data reuse
  local to an ordered, generated tile for this comparison.

## Invariants and estimates

All reductions start at positive zero and visit the same inner AOs
in ascending order. FP64 multiplication grouping, both independently
ordered density orientations, epilogue order and finite gates follow
the existing expressions. CUDA Hessian moving-grid XC compiles with
`--fmad=false`. The staged multiply is rounded at the same point in the
expression. The Cartesian contraction and reduction trees consume the
same FP64 panel layout. No public output is published until the
enclosing transaction has completed its audit.

The eight varying families contain 20 directional and 40 mixed
ordered sums per AO/point/right tuple. For 96 AOs, about 143,484 points
and 36 rights, their reduction loops perform about 8.57 trillion
FP64 adds and multiplies before tiling and 7.18 trillion after tiling.
The difference comes from sharing the first multiply for the 30
AO-first sums. A pre-cache operand-access model counts 24.37 TB of
scalar AO and density load requests in the old loops, allowing
identical indexed operands to be reused within each loop body. It
counts 3.58 TB of explicit global AO and density tile loads in the
candidate, including the density orientations and repeated tiles
across blocks. These are requested payload estimates. HBM and cache
traffic depend on warp broadcast, cache residency and compiler code
generation. The model excludes point weights, output stores, shared
loads, the retained invariant kernels and staging/publication costs.
For a concrete scale, 324 waves times point tiles produce 2,592
varying feature launches before and 972 after. The counts assume
the same four-right admission.

| HORM ID | Schedule | Logical mixed contractions |
| --- | --- | ---: |
| 6482 | 96 AOs use the ordered tiled path. | 1,296 |
| 946 | 76 AOs keep the incumbent path. | 576 |
| 24151 | 90 AOs keep the incumbent path. | 2,025 |

## Local checks

The grid geometry probe checks seven right columns against the
streamed scalar route across ordinary affine, fused and tiled s/p/d
fixtures. It includes coincident centers with supplied measure jets,
an odd point tail, an odd right group, and a case crossing the 4,096
point boundary. It checks the unchanged logical count, one byte
below minimum and one byte below a full wave, nonfinite refusal,
and recovery. The independent Becke fixture retains the coincidence
refusal. The tests contain no timing threshold.

Without a CUDA library build, deterministic generation, codegen
dependencies, compiler structure and host syntax were checked. A
temporary host emulation of the emitted kernels with block barriers
compared the incumbent and tiled launchers on 32 and 96 AOs with
signed, nonsymmetric input panels. All 14,080 feature outputs matched
bitwise and poison was rejected. On a host without CUDA, a focused
pytest run reported 171 passed and 159 skipped, with one Becke
displaced-value oracle test deselected because it also fails there on
the base revision. The device results are in the next section.

## H100 evidence

One H100 80GB, B3LYP/6-31G* spherical, Direct FP64, Treutler level 3, explicit
wide lease, warm SCF + Hessian. Paired fresh processes on master `9d0b83c23` with
the right-direction batches (#3446), without and with this change:

| HORM sample (AOs) | without | with |
| --- | ---: | ---: |
| 6482 (96) | 31.33 s | 29.14 s |
| 47464 (96) | 30.14 s | 27.77 s |
| 10055 (96) | 29.96 s | 27.63 s |
| 946 (76, incumbent path) | 10.91 s | 10.87 s |
| 24151 (90, incumbent path) | 24.95 s | 25.03 s |

- Raw Hessians differ by at most `3.2e-13 Eh/bohr^2` with identical work
  counters. The two incumbent-path samples are unchanged within run-to-run
  spread.
- The grid-geometry tests (69 passed), the dense semilocal and budget Hessian
  regressions and the factored-admission probe pass.
- Per-kernel registers, occupancy and the isolated feature-family time were not
  captured for this change; the endpoint times above are the evidence.

The tiled path applies only to complete 32-AO tiles. Extending it to partial
AO tiles would cover the 72–90 AO molecules of the cohort.

## References

- [#3446 right-direction batching](2026-12-01-moving-grid-xc-right-batches.md)
- `docs/maintainer/performance_engineering.md`
