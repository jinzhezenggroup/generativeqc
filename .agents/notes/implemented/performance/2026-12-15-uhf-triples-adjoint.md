# Reuse the first UHF triples evaluation for molecular forces

Status: implemented

Date: 2026-12-15

## Problem

The CUDA UHF (T) and (T+) force driver forms spin-sector energies and
occupied-orbital contributions before determining the reverse weights.
The second call to the triples evaluator used to run the primal kernel again
on every occupied triple. Only the cotangents were read from that call.

## Decision

Separate the CUDA energy and weighted adjoint passes. The same-spin and
mixed-spin AOT reverse kernels take the original tensor inputs, the energy
denominators and the output seed. They reconstruct their own intermediates.
Keep their finite checks, orbital energies, permutation maps, stream ordering
and cache limits unchanged. Storing intermediates across occupied triples
would make device storage depend on the number of triples.

The weighted adjoint returns zero energy fields and reports visited triples
and actual AOT contraction work. The public forward energy remains the sole
source of the occupation weights. The CPU driver and public ABI are unchanged.

## Evidence

The native F12 3530 CUDA test compares the split passes against a combined
pass for all four spin sectors. It checks the unscaled energies, occupied
contributions, five amplitude blocks, integral derivatives and additive work
counts with uniform and nonuniform seeds. A separate molecular gradient and
same-device timing comparison is required before production use.
