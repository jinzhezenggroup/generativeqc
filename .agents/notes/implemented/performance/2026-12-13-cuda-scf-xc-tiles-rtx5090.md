# Decision: Extend compact low-FP64 CUDA SCF XC tiles to UKS and meta-GGA within 128 AOs

Status: implemented
Date: 2026-12-13

## Problem

Issue #3521 asked to qualify workload-based automatic CUDA SCF XC tile selection
beyond compact gradient DF-RKS (`!requires_tau`, `spin_channels == 1`) across:

- kinetic-energy-density functionals (`requires_tau == true`, e.g. `r2SCAN`);
- unrestricted Kohn-Sham (`spin_channels == 2`, `UKS`);
- larger AO/grid domains (`nao > 256` up to `648` AOs); and
- devices beyond SM90 (`NVIDIA GeForce RTX 5090`, `sm_120`, `fp32_fp64_ratio == 64`),
  with matching stationary E-only and E+F profiles (holding force tiles fixed),
  at least three alternating cold-process repetitions, headroom-boundary and
  allocation-retry checks, and preserved explicit resource promises.

## Decision

1. **Extend `compact_gradient_scf_low_fp64_grid` and `compact_gradient_scf_tile`
   on low-FP64 high-SM devices (`compute_major >= 8 && fp32_fp64_ratio > 2`) for
   compact grids (`nao <= 128`, `65536 <= points <= 1048576`):**
   - **UKS GGA/hybrid (`spin_channels == 2`, `!requires_tau`)**: step down
     `16384 -> 8192 -> 4096 -> 2048 -> 1024` within the existing 1 GiB live-VRAM
     headroom reserve, charging `(1 + spin_channels) * 4 * sizeof(double) * nao`
     bytes/point (`3 * 4 * 8 * nao` for UKS, preserving `2 * 4 * 8 * nao` for RKS).
   - **Meta-GGA RKS and UKS (`requires_tau == true`, `spin_channels in {1, 2}`)**:
     select `16384` when `available >= reserve + bytes_per_point * 16384`, and
     retreat **directly to `1024`** when headroom is insufficient or on
     `std::bad_alloc` retry (`compact_gradient_scf_retry_tile`), bypassing the
     measured-regressing `2048..8192` compact point-batch valley.
2. **Keep `nao > 128` at `1024` for UKS and meta-GGA, and keep `nao > 256` at
   `1024` for all semilocal workloads**, because every measured wider-AO curve
   (`192`, `384`, `648` AOs) regressed monotonically under wider tiles.
3. **Keep `xc_force_tile_points` independently selected (`1024`) for UKS and
   meta-GGA**, and apply existing low-FP64 RKS GGA force-tile matching only
   after `prepare_cuda()` confirms the surviving SCF tile (preventing a
   `std::bad_alloc` SCF retreat from leaving a wider force tile behind).
4. **Leave full-rate FP64 devices (SM90, `fp32_fp64_ratio <= 2`) unchanged**,
   since this campaign measured RTX 5090 (`sm_120`) and did not re-qualify SM90.

## Rejected alternatives

1. **Extending wider tiles to `nao = 192..648` (`water8`, `water16`, `water27`):**
   Rejected because spatial active-AO sparsity (`prepare_point_batches`) dominates
   at larger AO counts; widening the tile expands per-tile active-AO unions and
   regresses complete E+F times (`0.54x–0.99x` at 192 AO, `0.63x–0.99x` at 384 AO,
   `0.87x–0.93x` at 648 AO).
2. **Halving meta-GGA tiles through `8192 -> 4096 -> 2048` on low headroom / OOM:**
   Rejected because `CudaXcPlan::prepare_point_batches` packs `plan.tiles = 2..4`
   into its 128 MiB compact batch arena at intermediate tiles (`2048..8192` for
   RKS, `2048..4096` for UKS), causing severe `0.52x–0.91x` regressions on `r2SCAN`.
   At `16384` (`100.6 MiB/tile` for 96-AO RKS, `151 MiB/tile` for UKS), two tiles
   exceed 128 MiB so `plan.tiles` drops to `1` and executes the fast unbatched
   wide-tile kernel directly.
3. **Extending SM90 (`fp32_fp64_ratio <= 2`) without SM90 measurements:**
   Rejected to maintain strict hardware-qualified default promotion.

## Invariants

- Explicit `KsOptions(tile_points=...)` and `KsOptions(force_tile_points=...)`
  always take precedence over automatic tiling.
- Explicit numeric resource promises (`ResourceBudget`, `memory_budget_bytes`,
  active device ledger) retain the conservative `256`-point owner.
- `compact_gradient_scf_retry_tile` guarantees bounded `std::bad_alloc` retreat
  down to `256` (`16384 -> 1024 -> 256` for `requires_tau`; power-of-two halving
  to `1024 -> 256` otherwise).
- Changing XC tile width preserves machine-precision numerical invariance
  (`|dE| <= 1e-12 Ha`, `max |dF| <= 2e-11 Ha/Bohr`).

## Evidence

Measured on NVIDIA GeForce RTX 5090 (`sm_120`, `32607 MiB`, CUDA `12.9.86`,
`RelWithDebInfo`, `GENERATIVEQC_CUDA_FAST_COMPILE=OFF`, Slurm jobs `26807` and
`26808` on `node1`), 3 alternating ABBA cold-process repeats per pair, force tile
held fixed at `1024` for all E+F workloads (`benchmarks/ks_xc_tile_qualification.py`).
Acquisition build identity: source commit `e42ae68dc1`, native `libgenerativeqc.so`
SHA256 `e77aa602677a2498953613611dd318230da0374fc5dd943f8af5dab492688d4b`; post-patch
live policy verification build SHA256
`4cb24f16393d2914c48955dcf7909b04656c98ffdf713ed3f09940db97a19476`. Per-repeat raw
JSON records are archived alongside the Slurm jobs (`tile_curves_rtx5090.json` and
`tile_curves_compact_and_w27_rtx5090.json`) and reproducible via
`python3 benchmarks/ks_xc_tile_qualification.py --repeats 3 --output <path>`.

### Compact domain (`water4-def2svp`, 96 AO, 196,608 grid points) — `1024` vs `16384`

| Workload | Mode | Base 1024 (s) | Cand 16384 (s) | Median Speedup [min, max] | SCF Iters (Base/Cand) | Fock Builds (Base/Cand) | `|dE|` (Ha) | Max `|dF|` (Ha/Bohr) |
| :--- | :--- | ---: | ---: | :--- | :---: | :---: | ---: | ---: |
| `r2scan-rks` DF | E+F | 1.827 | 1.715 | **1.059x** [1.053, 1.067] | 11 / 11 | 11 / 11 | 2.84e-13 | 5.15e-14 |
| `r2scan-rks` DF | E | 1.149 | 1.050 | **1.115x** [1.040, 1.130] | 11 / 11 | 11 / 11 | 1.71e-13 | n/a |
| `r2scan-rks` Direct | E+F | 2.321 | 2.095 | **1.085x** [1.030, 1.108] | 11 / 11 | 11 / 11 | 1.14e-13 | 7.48e-14 |
| `r2scan-uks` DF | E+F | 2.363 | 2.061 | **1.145x** [1.130, 1.156] | 15 / 15 | 15 / 15 | 5.68e-14 | 6.86e-12 |
| `r2scan-uks` DF | E | 1.640 | 1.428 | **1.149x** [1.148, 1.179] | 15 / 15 | 15 / 15 | 1.71e-13 | n/a |
| `pbe-uks` DF | E+F | 1.875 | 1.767 | **1.061x** [1.031, 1.063] | 15 / 15 | 15 / 15 | 1.14e-13 | 3.21e-12 |
| `pbe-uks` DF | E | 1.127 | 1.048 | **1.061x** [1.061, 1.076] | 15 / 15 | 15 / 15 | 0.00e+00 | n/a |
| `pbe-uks` Direct | E+F | 2.184 | 2.048 | **1.067x** [1.056, 1.068] | 13 / 13 | 13 / 13 | 1.14e-13 | 9.64e-13 |
| `pbe0-uks` DF | E+F | 1.895 | 1.813 | **1.044x** [1.036, 1.045] | 14 / 14 | 14 / 14 | 1.14e-13 | 1.07e-12 |

### Retained negative evidence (`nao >= 192` and intermediate meta-GGA tiles)

- `r2scan-rks` `water4` (96 AO) intermediate tiles: `2048` `0.90x–0.94x`,
  `4096` `0.73x–0.84x`, `8192` `0.52x–0.67x`.
- `r2scan-uks` `water4` (96 AO) intermediate tiles: `2048` `0.81x–0.85x`,
  `4096` `0.59x–0.68x` (`8192` `1.11x–1.18x`).
- `water8-def2svp` (192 AO, 393,216 pts): `r2scan-rks` E/E+F `0.54x–0.96x`,
  `pbe-uks` E/E+F `0.95x–0.99x` across `2048..16384`.
- `water16-def2svp` (384 AO, 786,432 pts): `pbe-rks` `0.95x–0.99x`,
  `r2scan-rks` `0.63x–0.96x`, `pbe-uks` `0.90x–0.97x` across `2048..16384`.
- `water27-def2svp` (648 AO, 1,327,104 pts): `pbe-rks` `0.931x` (2048),
  `0.904x` (4096), `0.869x` (8192).

## Consequences

- Compact `nao <= 128` UKS and meta-GGA workloads on low-FP64 high-SM CUDA
  devices gain 4.4%–14.9% complete cold-process E+F/E throughput without
  affecting larger systems, SM90 schedules, force-tile independence, or resource
  promises.

## Revisit when

- `CudaXcPlan::prepare_point_batches` is revised to eliminate the small
  `plan.tiles = 2..4` overhead valley on meta-GGA workloads, or
- Paired cold-process tile curves are measured on full-rate FP64 devices (SM90 /
  SM100) for UKS or meta-GGA workloads.

## References

- Issue #3521, `src/dft/ks_tile_policy.hpp`, `src/methods/dft_method.cpp`,
  `benchmarks/ks_xc_tile_qualification.py`, `tests/python/test_ks_tile_policy.py`.
