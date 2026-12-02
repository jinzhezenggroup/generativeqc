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

| HORM ID | Expected schedule | Logical mixed contractions |
| --- | --- | ---: |
| 6482 | 96 AOs use the ordered tiled path. Test the 2x gate on the matched feature time. | 1,296 |
| 946 | 76 AOs use the incumbent path. Check endpoint nonregression. | 576 |
| 24151 | 90 AOs use the incumbent path. Check endpoint nonregression. | 2,025 |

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
bitwise and poison was rejected. The Becke displaced-value oracle
failure on this host reproduced on the base revision. A focused
pytest run with that test deselected reported 171 passed and 159
skipped. Device
numerical parity, register counts, spills, occupancy, and timing
still require the H100 check.

## H100 verification

Use the same H100 80GB, driver, Release SM90 build settings and pinned
HORM AOT inventory and inputs as the stack4 capture. Use two clean build
directories, one from the matched stack4 tree (dba662bf0 locally) and
one with E6 applied. Include the `b3lyp_rks` stationary closure, match the captured build's
radial coverage, and set
`GENERATIVEQC_ENABLE_HESSIAN_AOT_LEAVES=ON`,
`GENERATIVEQC_ENABLE_CUDA=ON`,
`GENERATIVEQC_BUILD_TESTS=ON` and
`GENERATIVEQC_CUDA_FAST_COMPILE=OFF`. Verify the launcher with
`--version`, set both CMake compiler launchers, and retain
`--show-stats` and the loaded library SHA-256 per arm.

```bash
cmake --build "$BUILD" --target generativeqc generativeqc_hessian_aot \
  generativeqc_stationary_force_manifest \
  generativeqc_cuda_grid_geometry_probe generativeqc_cuda_wb97mv_grid_probe \
  generativeqc_ks_wb97mv_grid_probe generativeqc_ks_wb97mv_hessian_probe \
  generativeqc_cuda_cpks_probe
export PYTHONPATH="$PWD/python:$PWD"
export GENERATIVEQC_LIBRARY="$BUILD/libgenerativeqc.so"
export GENERATIVEQC_CUDA_GRID_GEOMETRY_PROBE="$BUILD/generativeqc_cuda_grid_geometry_probe"
export GENERATIVEQC_CUDA_WB97MV_GRID_PROBE="$BUILD/generativeqc_cuda_wb97mv_grid_probe"
export GENERATIVEQC_KS_WB97MV_GRID_PROBE="$BUILD/generativeqc_ks_wb97mv_grid_probe"
export GENERATIVEQC_KS_WB97MV_HESSIAN_PROBE="$BUILD/generativeqc_ks_wb97mv_hessian_probe"
export GENERATIVEQC_CUDA_CPKS_PROBE="$BUILD/generativeqc_cuda_cpks_probe"
export GENERATIVEQC_WB97MV_HESSIAN_CUDA_TEST=1
python -m pytest -q tests/python/test_native_grid_geometry_admission.py \
  tests/python/test_native_grid_geometry.py \
  tests/python/test_wb97mv_nuclear_grid.py tests/python/test_wb97mv_native_grid.py \
  tests/python/test_wb97mv_native_fock.py tests/python/test_wb97mv_fock_lifetime.py \
  tests/python/test_ks_cpks.py tests/python/test_semilocal_cartesian_hessian_cuda.py \
  tests/python/test_native_hessian_budget.py
```

Use `horm-work/gpu-dev/gqc_hessian.py` with the pinned
`tuning-ts1x.npz,speed-ts1x.npz`, `6-31gs-pyscf270.json` and
`cc-pvdz-jkfit-pyscf270.json`. Alternate arms in at least four paired
fresh processes for each ID. Within each process run `--ids "$id,$id"`
with `--mode direct --method b3lyp-rks --representation spherical
--grid-level 3 --grid-gib 32 --integral-gib 16 --device-gib 64`.
Compare each finite raw FP64 matrix without symmetrizing, projecting or
rounding it. Use shape 36x36, 24x24 or 45x45 for 6482, 946 or 24151,
respectively. Check maximum absolute element difference at most
1e-12 Eh/bohr² in every pair, record the worst matrix coordinate and
bit equality, and compare asymmetry and translational residuals.
All directions must converge under the same settings. Match
`grid_mixed_contractions`, other grid work and induced Fock receipts.
Collect untraced SCF + Hessian endpoint times for cold and warm
calls and check nonregression on 946 and 24151.

Use a separate Nsight Systems capture with the same node-level
CUDA-graph tracing and warm-up as the original profile. Isolate
the corresponding CPKS/moving-grid interval. Sum the two old
varying kernel families and all three new tiled launches, and report
retained invariant kernels, panel I/O, staging, Cartesian contraction
and potential reductions. Require the matched varying feature time
to be at most half on 6482. Use cuobjdump `--dump-resource-usage`
and a separate counter run to compare per-kernel registers, local
memory/stack, active warps and global/L2/DRAM traffic. Keep the
streamed and #3446 fallback receipts on the constrained lease.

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

The tiled path applies only to complete 32-AO tiles. Extending it to partial
AO tiles would cover the 72–90 AO molecules of the cohort.

## References

- [#3446 right-direction batching](2026-12-01-moving-grid-xc-right-batches.md)
- `docs/maintainer/performance_engineering.md`
- `horm-work/gpu-dev/prof_seq2.sh`
