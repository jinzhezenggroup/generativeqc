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

## Lowering threshold

The general indexed profile still starts at 512 AOs. The compact
exception applies to potential assembly and needs the executed 8,192-point
tile. Density contraction keeps its existing qualification. The mapped
density crossover note measured fixed-density contraction on 128–512
point tiles. The larger point reduction amortizes per-tile dispatch and the symmetric
scatter for potential assembly. The contraction uses the same indexed AO
map and FP64 point coefficients.

## Validation

Fitted H100 off-block cold energy-and-force pairs on two grid sizes
resolved mean endpoint savings of 100.823 ms and 270.725 ms from the
potential-enabled change. Seven and eight of eight controls exceeded
repeat spread, respectively. The largest recorded provider-plus-matrix
charge was 100,782,368 bytes. Physical Fock counts and the radial route
matched, and the operator-matched energy and force oracle checks passed.

On the no-switch H100 library, every fitted control used matching
8,192-point SCF and force tiles. The indexed provider served all 198
physical fitted Fock builds with the unbatched point launcher. Exact
corrections kept the incumbent potential on every build.

## Refs

#1876, #3522, #3575

🤖 Generated with [Claude Code](https://claude.com/claude-code)
