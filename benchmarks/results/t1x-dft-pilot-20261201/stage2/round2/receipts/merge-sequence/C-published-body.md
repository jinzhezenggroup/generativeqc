# perf(dft): pair an 8,192-point fitted XC tile with indexed FP64 Vxc

## Complete-call evidence

Cold, untraced complete energy-and-force calls on H100 compared the tile
and Vxc change on top of A, `112707e0f` (AC), with packed storage alone,
`0207d7211` (A). Both were built on master `a0db0526f` using controls
outside the evaluation cohorts (off-block). The combined change saved a mean
107.905 ms at L3 and 294.715 ms at L5 across paired medians. The mean
repeat spreads were 23.556 and 34.486 ms. All eight fitted controls
exceeded their own spread at each level. The largest paired energy
and force-component differences were 4.547474e-13 Eh and
6.932410e-11 Eh/Bohr. The independent oracle maxima were
6.239787e-9 Eh and 4.796858e-6 Eh/Bohr. The routes, convergence and
physical Fock counts were preserved.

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
`python/generativeqc_compiler/dft/xc_lowering_profile.py:21–48`.
The existing native XC owner binds that portfolio in
`src/dft/cuda_xc.cpp:625–660`. The selected native symmetric-product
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

The earlier attribution used diagnostic revision `6c00bde76` on base
`12b414de5`. Alternating
complete fitted energy-and-force calls measured mean endpoint savings
of 100.823 ms at L3 and 270.725 ms at L5 from the potential-enabled
change. Both arms used 8,192-point tiles. Seven and eight of eight
controls exceeded repeat spread, respectively. The separate tile
increment on `fcf4366d5` on the same base measured 19.2 ms at L3
and 19.8 ms at L5. At L5, zero of
eight tile-only cases exceeded repeat spread. The tile travels with
the potential provider it enables. The largest
recorded provider-plus-matrix charge was 100,782,368 bytes. Physical Fock
counts and the radial route matched, and the operator-matched energy and
force oracle checks passed.

Qualification of AC and the force panel change on top of it,
`3e8dc193c` (ACB), confirmed matching 8,192-point
SCF and force tiles for every fitted control. In each arm the indexed
provider served all 198 physical fitted Fock builds with the unbatched
point launcher. Exact corrections kept the incumbent potential on
every build. The earlier combined Automatic build `2dd4c24db` supplied
selection and oracle evidence. The source-matched timing above uses
the final parent and PR trees.

#3579 is in the base and owns the retained-mode compression. It leaves
the XC portfolio selection independent.

## Tests

- `tests/python/test_ks_tile_policy.py` exercises default and explicit
  tile selection, the joint headroom boundary, stationary force matching,
  a tile descent, batched-point exclusion and the executed-tile readback.
- `tests/python/test_cuda_lowering_profile.py` compiles the emitted
  potential adapter to exercise the 8,192-point exception and its
  exclusions alongside the ordinary 512-AO and density profiles.
- `tests/python/test_cuda_ks_local_ao_capability.py` updates its host
  potential-binding stub for the additional workload argument. It still
  checks that the prepared physical layout propagates to the KS owner.
  The existing potential-lowering regressions retain their tolerances.
- At `112707e0f`, pre-commit passed on all changed files and the affected
  qz CPU suite passed 151 tests. The suite skipped 48 CUDA-device cases.

- `tests/python/test_ks_mixed_retry_handoff.py` supplies the executed
  layout accessor when the host double exercises the traced device XC
  branch. The strict retry and cleanup assertions still execute.

- At `abb036224`, pre-commit and all three workflow partitions passed on qz CPU. Core-a, core-b and core-c reported 21,869, 22,750 and 14,426 passing tests.

The test-only follow-up `88e71e218` also runs the native potential
preparation method with the emitted adapter. One 8,192-point layout
uses the indexed provider without a batch launcher and the incumbent
provider with a batch launcher. On qz, the targeted lowering and tile
suite passed 98 tests. Temporarily bypassing the native guard made the
batch case fail while the unbatched case still passed. Pre-commit passed.

## CUDA ownership

```text
generated capability: indexed FP64 XC potential lowering for the compact 8,192-point tile
handwritten scientific CUDA LOC: +0 / -0
runtime CUDA LOC: +3 / -2
legacy production path removed: no
retained duplicate reason: none
```

`tools/report_cuda_ownership.py` checked 472 inventoried source files
against merged A (#3580). Its one-line net runtime change is in the
XC provider interface. The existing compiler portfolio and native
GEMM-and-scatter provider own the contraction. The generated families
and semantic ownership classifications stay unchanged, so the manifest
shards stay as they are.

## Refs

#1876, #3522, #3575, #3579, #3580

🤖 Generated with [Claude Code](https://claude.com/claude-code)
