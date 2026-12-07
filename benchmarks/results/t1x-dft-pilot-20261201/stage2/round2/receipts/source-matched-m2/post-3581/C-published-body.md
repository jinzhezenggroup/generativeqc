# perf(dft): pair an 8,192-point fitted XC tile with indexed FP64 Vxc

## Complete-call evidence

Cold, untraced, complete energy-and-force calls on one H100 compared
master `2d8e0b596` with this change at `69798d3c0`. Both builds
include #3581, #3583, #3584 and #3586. The comparison uses controls
outside the evaluation cohorts (off-block). Each control contributed
three to seven alternating pairs.

| Fitted controls | Mean paired saving | Mean repeat spread | Controls above their own spread |
| --- | ---: | ---: | ---: |
| L3 | 26.072 ms | 20.049 ms | 6/8 |
| L5 | 67.569 ms | 15.984 ms | 8/8 |

On the 13 exact-erf controls at each level, the mean paired savings
were 3.381 ms at L3 and
1.334 ms at L5, within the no-regression
bounds set by their mean repeat spreads of
67.262 and 56.805 ms.

Across fitted plain pairs, the largest energy and force-component
differences were 3.41061e-13 Eh and 9.13761e-11 Eh/Bohr. The largest
differences against the operator-matched reference were 6.24021e-09 Eh
and 4.79694e-06 Eh/Bohr.

Across exact plain pairs, the largest energy and force-component
differences were 3.97904e-13 Eh and 4.5951e-12 Eh/Bohr. The largest
differences against the operator-matched reference were 1.62288e-10 Eh
and 5.10247e-06 Eh/Bohr.

Select an 8,192-point automatic SCF XC tile for a compact paired fitted
owner, and use the matching stationary XC tile when its force quote fits.
Reuse the existing indexed strict-FP64 symmetric GEMM and scatter on an
executed 8,192-point SCF tile. The compiled point functional, density
projection, energy reductions and stationary derivative algebra keep their
existing implementations.

## Scope

Singleton, restricted, strict-FP64 CUDA DF with all-electron spherical
orbital shells through d and auxiliary shells through g. The range is
64–124 orbital AOs and 376–761 auxiliary functions, with an explicit bound
below 1,024. Both the full-range and erf exchange owners must have fitted
response. Compact gradient-dependent grid work, FP64 matrix acceleration,
an active AO map and an unbatched point launcher qualify the optional
potential owner under its existing 128 MiB limit.

The tile quote reserves 1 GiB plus two FP64 four-jet AO windows. The
SCF tile descends through the bounded incumbent choices on low headroom.
A tile of 4,096 or below keeps the incumbent potential provider. An
automatic force tile is matched only when the stationary owner has
headroom. Nonlocal correlation, an exact radial correction, Direct,
unrestricted and fleet calls, caller DF budgets, explicit layouts,
capacities or XC tiles and out-of-envelope shapes keep their selection.

## Ownership

The compiler defines the contraction AᵀW + WᵀA in
`potential_panel_program` at
`python/generativeqc_compiler/dft/xc_potential_lowering.py:21–36`.
It emits the candidate portfolio at lines 39–84 and its
workload qualification in
`python/generativeqc_compiler/dft/xc_lowering_profile.py:21–60`.
The existing native XC owner binds that portfolio in
`src/dft/cuda_xc.cpp:636–670`. The selected native symmetric-product
provider calls vendor FP64 `cublasDgemm` and launches native indexed
scatter in `src/tensor/cuda_symmetric_product.cuh:206–257`.
The generated XC point program and native tiling remain in their
existing ownership layers.

## Lowering threshold

The general indexed profile still starts at 512 AOs. The compact
exception applies to potential assembly and needs the executed 8,192-point
tile. Density contraction keeps its existing qualification.
`2026-10-05-mapped-xc-density-crossover.md` measured fixed-density
contraction on 128–512-point tiles. Potential assembly at 8,192 points
amortizes per-tile dispatch and symmetric scatter over a larger point
reduction. It uses the same indexed AO map and FP64 point coefficients.
The compact lowering exception is recorded in
`2026-12-06-compact-fitted-range-xc-potential.md`.

## Validation

All 42 control-levels passed the operator-matched oracle check on both
current builds. Routes, convergence, iterations and physical Fock counts
matched. The fitted candidate used 8,192-point SCF and force tiles and
the indexed provider on all 198 fitted Fock builds. Exact-erf
controls kept the incumbent potential. The largest fitted resident-AO
allocation was 2,177,943,232 bytes. The largest recorded
potential-provider-plus-matrix charge was 100,782,368 bytes.

#3584's resident AO precedes the optional indexed provider so that the
provider's quote uses the remaining capacity. The force tile rechecks
live headroom after preparation. The low-FP64 tile policy and the
explicit-tile choices retain their incumbent behavior. #3586's staged
ordered DIIS is common to both arms.
#3581's channel-parallel compensated totals ran on both arms. Separate
CUDA launch captures found split-K tiled potential on master for both
routes, and on the exact route of this change. The fitted candidate
used the indexed provider for potential assembly. The endpoint
comparison uses the post-#3581 baseline.


An earlier source-matched run on master `a0db0526f` compared the tile
and Vxc change on top of packed storage, `112707e0f`, with packed
storage alone, `0207d7211`. It measured 107.905 and 294.715 ms
of paired endpoint saving at L3 and L5. The separate potential
attribution on diagnostic `6c00bde76` on `12b414de5` measured
100.823 and 270.725 ms, with both arms using 8,192-point tiles.
The tile-only increment on `fcf4366d5` on that base measured
19.2 and 19.8 ms. At L5, zero of eight tile-only cases exceeded their
repeat spread. The tile travels with the potential provider it enables.

## Tests

- `tests/python/test_ks_tile_policy.py` exercises default and explicit
  tiles, the preserved low-FP64 descent, the stationary-tile headroom
  check and the executed-tile readback.
- `tests/python/test_cuda_lowering_profile.py` compiles the emitted
  potential adapter with the native preparation method. It exercises the
  8,192-point exception, the batched and low-FP64 refusals, and the exact
  and one-byte-short shared quote. The ordinary 512-AO indexed profile
  and density checks still run.
- `tests/python/test_cuda_ks_local_ao_capability.py` and
  `tests/python/test_ks_mixed_retry_handoff.py` supply the layout,
  launcher and capacity interfaces to their host doubles. Their
  precision, retry and cleanup assertions still run.
- At `69798d3c0`, pre-commit and the core-a, core-b and core-c workflow
  partitions passed on qz CPU, with 17,748, 19,270 and 22,045 passing tests.

## CUDA ownership

```text
generated capability: indexed FP64 XC potential lowering for the compact 8,192-point tile
handwritten scientific CUDA LOC: +0 / -0
runtime CUDA LOC: +4 / -2
legacy production path removed: no
retained duplicate reason: none
```

`tools/report_cuda_ownership.py` checked 472 inventoried source files
against master `2d8e0b596`. Its two-line net runtime change is in the
XC provider interface. The existing compiler portfolio and native
GEMM-and-scatter provider own the contraction. The generated families
and semantic ownership classifications stay unchanged, so the manifest
shards stay as they are.

## Refs

#1876, #3522, #3575, #3579, #3580, #3581, #3583, #3584, #3586

🤖 Generated with [Claude Code](https://claude.com/claude-code)
