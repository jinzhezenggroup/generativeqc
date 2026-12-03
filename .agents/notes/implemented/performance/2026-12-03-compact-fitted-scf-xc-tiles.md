# Decision: Size compact fitted CUDA SCF XC tiles by workload

Status: implemented
Date: 2026-12-03

## Problem

Small AO panels with many XC grid points spend a substantial share of each
Fock build dispatching tile operations. The existing nonlocal schedule has
a separate balance between grid work and retained storage.

## Decision

Use the automatic policy for unbudgeted, gradient-bearing, fused FP64 CUDA
DF-RKS work without kinetic-energy density. Require at most 128 AOs and
65,536 to 1,048,576 grid points. Qualify the device for full-rate FP64
matrix operations. Query live device free bytes during preparation and
require 1 GiB plus two four-jet FP64 AO windows for the candidate. Try
4096 and then 2048, with 1024 as the compact-workload floor. A raced
allocation can retry the smaller sizes before the existing conservative
256-point fallback.

## Invariants

Select the force tile independently. The tested unbudgeted DF cases keep
their 1024-point force tile. Explicit tiles, numeric resource promises,
Direct, UKS, nonlocal and kinetic-energy-density work keep their existing
schedules. Preserve the grid and SCF convergence controls.

## Evidence

H100 tune runs alternate base and candidate over three cold-process
repetitions with one math thread. Endpoint times exclude the warm-up.
Semilocal PBE is energy-only. Packaged r2SCAN supplies the semilocal
energy-and-force control.

| Method and grid | Streams | Base / candidate endpoint | Max energy drift (Eh) | Max force drift (Eh/Bohr) |
| --- | ---: | ---: | ---: | ---: |
| b3lyp-df-l3 | 2 | 1.0997× | 2.84e-13 | 5.01e-13 |
| b3lyp-direct-l3 | 2 | 0.9979× | 3.41e-13 | 1.09e-12 |
| pbe-df-l3 | 2 | 1.1528× | 3.41e-13 | — |
| r2scan-df-l3 | 2 | 0.9960× | 0 | 1.58e-13 |
| wb97mv-df-l3 | 1 | 0.9992× | 2.27e-13 | 2.38e-10 |
| wb97x-df-l3 | 6 | 1.1085× | 4.55e-13 | 1.19e-10 |
| wb97x-df-l5 | 6 | 1.1969× | 3.98e-13 | 1.06e-10 |
| wb97x-direct-l3 | 1 | 0.9994× | 2.27e-13 | 6.48e-13 |

The initial four-work-jet r2SCAN prototype reached 0.9678× on its paired
L3 streams. The kinetic-energy-density workload retains the incumbent
tile.

The aggregates divide the sums of the paired stream medians. The complete
per-frame work and memory receipts are retained with the tune diagnostics.

## Revisit when

Qualify larger AO/grid workloads, UKS and other device classes with paired
endpoint, numerical and device-memory evidence before expanding promotion.
Measure GGA analytic-force endpoints when a matching stationary profile is
packaged.

## References

#3461 and #3470.
