# Decision: Reuse scalar AO grid factors across a primitive contraction

Status: implemented
Date: 2026-12-01

## Problem

First-order AO jets are rebuilt on the CPU during semilocal SCF quadrature
when a complete geometry-bound AO grid does not fit. The production WASM
benzene trace attributed about 40 seconds to semilocal XC in 14 Fock builds.
Caching the full grid, reducing the grid, or relying on SIMD would not solve
the same problem under the existing browser memory and portability constraints.

## Decision

- Decode the selected Cartesian or spherical terms once per shell group, not
  per primitive and point. Cache the undifferentiated axis powers at each
  point after the first nonzero radial weight. The differentiated powers
  still come from the existing exponent-dependent generated evaluator.
- For the common value/gradient orders, reuse the left-to-right product
  prefixes and directly emit the four CCA slots. The general jet loop still
  serves orders two and three. Neither route changes the primitive/term
  summation order, underflow skip, normalization or grid.
- Scratch is bounded by the existing ten-component shell group, with no heap
  allocation and no change to admission or the optional indexed AO map.

## Evidence

- Native DFT tests compare the low-order outputs to the general jet prefix,
  finite-difference the values, and verify spatially selected records and a
  fully underflowed tail. The fixtures include signed multi-primitive
  contractions in Cartesian and spherical bases through f. DFT integral
  source and stationary integral gradient suites also passed.
- Full CPU WASM A/B on one EPYC 7K62 host under Node 22 (one run per variant on
  separate pinned cores). The baseline is the deployed CPU engine with
  stationary-force batching. The candidate relinks that same build with only
  the AO grid object changed. Cartesian benzene PBE0/6-31G(d,p), grid 3, analytic
  forces, 120 AOs: **137.86 → 135.08 s** prepare + execute; semilocal SCF XC
  **39.85 → 36.50 s**. Neither timing includes loading the WASM module.
- Both WASM jobs took 12 SCF iterations and 14 Fock builds, evaluated 143,556
  grid points per semilocal build and 144,220,236 primitive ERI derivatives.
  Energies and forces matched exactly in this comparison. Maximum force
  difference against the existing PySCF analytic-force oracle (including grid
  response) was `5.06e-9 Eh/Bohr`. Peak process RSS was about 401/399 MiB;
  this includes Node and is not browser JS heap or WASM-only memory.
- The same full native CPU endpoint on `93154a9af`, with the scalar linear
  algebra provider and both runs pinned to the same single core, took
  **151.02 → 147.78 s** process wall time, with **94.48 → 91.16 s** in SCF.
  There were 12 SCF iterations and 14 physical Fock evaluations in both
  runs, as well as identical force quartet and primitive counts
  (1,101,591 and 144,219,792). Energy, forces and peak RSS (~1,616 MiB)
  matched. The maximum difference from the same PySCF force reference was
  `5.23e-9 Eh/Bohr`.

## Consequences

This reduces repeated scalar arithmetic without adding a backend, threads,
or a retained full-grid buffer. ERI derivatives are unchanged and remain the
largest timed individual operation in the WASM force endpoint. Do not infer
Edge or Safari acceleration from the Node sample alone.
