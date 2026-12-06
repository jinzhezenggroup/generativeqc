# Pair an 8,192-point fitted XC tile with indexed FP64 potential assembly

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

The compiler emits the candidate portfolio and its workload qualification
in `python/generativeqc_compiler/dft/xc_potential_lowering.py:68–84`.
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

On H100, alternating complete fitted energy-and-force calls resolved
mean endpoint savings of 100.823 ms and 270.725 ms from the
potential-enabled change. Both arms in this comparison used the
8,192-point tiles. The provider requires that tile, which is included
in this change. The standalone tile comparison did not resolve the
larger-grid saving. Seven and eight of eight controls exceeded repeat
spread for the potential-enabled change, respectively. The largest
recorded provider-plus-matrix charge was 100,782,368 bytes. Physical Fock
counts and the radial route matched, and the operator-matched energy and
force oracle checks passed.

On the rebased Automatic H100 library, every fitted control used matching
8,192-point SCF and force tiles. The indexed provider served all 198
physical fitted Fock builds with the unbatched point launcher. Exact
corrections kept the incumbent potential on every build.

#3579 is in the base and owns the retained-mode compression. It leaves
the XC portfolio selection independent.

## Refs

#1876, #3522, #3575, #3579

🤖 Generated with [Claude Code](https://claude.com/claude-code)
