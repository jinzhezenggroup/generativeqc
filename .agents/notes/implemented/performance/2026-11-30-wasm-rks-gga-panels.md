# Decision: Stream restricted GGA quadrature through FP64 WASM panels

Status: implemented
Date: 2026-11-30

## Problem

After shell-direct ERIs removed the integral-memory cliff, compact B3LYP still
spent tens of seconds per iteration in scalar grid-by-AO-pair quadrature. For
166-AO Cartesian naphthalene, the profile showed 34.7 s in the first J/K build
and 41.7 s in the remaining physical evaluation. Subsequent builds were about
28 s in each part. Changing ERI cache policy alone would not fix the grid work.

## Decision and invariants

The WASM restricted semilocal GGA evaluator reuses the already-linked Eigen
LP64 provider. Tile-local `Phi D` supplies the density and gradient for exactly
symmetric density matrices. The panel is then overwritten by the weighted AO
jet `W`, and the potential is `Phi^T W + W^T Phi`. The signs of grid weights are
preserved. Only the accumulation order changes: AO basis, coordinates, grid,
functional, exact exchange and FP64 precision stay the same.

The panel has an 8 MiB cap, independent of full grid size. Small jobs, other
ingredient masks, inexact density symmetry, unavailable LP64, and allocation
failure keep the scalar schedule. Near density cancellation, use the original
scalar point features instead of changing a sign or zero branch. If internal
matrix scratch allocation fails after accumulation starts, release the panel
and retry the whole quadrature with clean output buffers. No native-CPU
default changes in this decision.

## Evidence

Node 22.22.0 / Emscripten 4.0.21 on the development host. The trace-enabled
wrapper routes `GENERATIVEQC_DF_PROGRESS_TRACE` to `/dev/stderr`; the WASM
image is unchanged. B3LYP grid level 3, Cartesian basis, fresh WASM instance
per endpoint. Times exclude module download/initialization.

| Endpoint | Prior WASM | Panel WASM | Panel work / heap |
| --- | ---: | ---: | --- |
| CO₂, 6-31G(d), energy + forces | 11.40 s | 6.77 s | 14 iterations, 16 Fock builds, 42,282 grid points, 50.25 MiB |
| Six separated waters, 6-31G(d,p), energy only | 374.8 s | 101.49 s | 14 iterations, 16 Fock builds, 202,188 grid points, 43.5 MiB |
| Naphthalene, 6-31G(d), energy only | Timed out at 600 s; 10 iterations | 649.74 s | 16 iterations, 18 Fock builds, 219,644 grid points, 281.56 MiB |

Independent PySCF 2.14.0: CO₂ energy error below `1.0e-7 Eh` and maximum force
error below `1.2e-5 Eh/bohr`; prior vs. panel force difference below `8e-13
Eh/bohr`. Separated-water energy error below `2.0e-7 Eh`; the panel run
computed 109,746 shell quartets on the first build and replayed them on each
subsequent build (3,344,760 screened per build). Naphthalene converged to
`-385.8875741759652 Eh`, within `2.59e-7 Eh` of PySCF. The timed-out baseline
cannot supply a complete-endpoint speedup ratio.

The fixed compact case is available as `node examples/web/wasm-direct-smoke.mjs
build-web/examples/web/site compact`. The first naphthalene grid call fell to
7.65 s and later calls take about 7.4 s. Both versions compute 3,553,045 shell
quartets on the first build; on later builds both recompute 2,675,128 and
replay 877,917. Schwarz screens 729,156 on every build. The complete panel
endpoint visited 3,953,592 XC points and computed 49,030,221 shell quartets.
J/K accounted for 498.04 s of the endpoint, so the next compact bottleneck is
regeneration of uncached integrals, not the heap cap or grid quadrature. A J/K
reuse change needs a separate matched comparison.

The WASM suite (including the new CO₂ force regression) and local no-GPU
Chromium UI smoke passed. These are not Windows Edge or iOS speed claims.
