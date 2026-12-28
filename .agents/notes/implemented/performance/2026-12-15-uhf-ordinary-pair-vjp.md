# Compile the ordinary UHF pair pullback separately

Status: implemented

Date: 2026-12-15

## Problem

Ill-conditioned correlation fits use the UHF host AOT pair schedule with
compensated CUDA GEMMs. To return separate conventional MP2 and explicit F12
force components, that schedule calls the joint pair VJP twice with seeds
`(1, 0)` and `(0, 1)`, in ordinary and F12 order. A zero runtime seed still
executes the associated GEMMs and stages the intermediates.

## Decision

Generate an additional CPU AOT VJP from the ordinary energy output of each
existing density-fitted pair program. The compiler transposes the same ordinary
expression and emits only its live inputs and cotangents. The same-spin path
updates the Fock matrix and the selected fitted and raw Coulomb factors. The
opposite-spin path updates both Fock matrices, the fitted alpha factor and the
raw beta Coulomb factor.

Use the ordinary VJP for the conventional force component on the compensated
CUDA route and dispatch its contractions through the existing compensated
callback. Keep the joint VJP for the F12 component, the host route and weighted
seeds such as those used by (T+). The CUDA pair evaluator still handles its
existing well-conditioned route.

Changing the pair contractions to ordinary double precision would remove the
compensation required by the fit. Combining the two component seeds in one
pullback would lose the independent component forces.

## Evidence

A baseline CH₂O₃ focal center evaluation took 7,278.27 s, including 589.27 s across
114,165 profiled double-double GEMMs. Its two CCSD slots accounted for 114,072
of those calls. Counting the generated GEMM schedules at their measured shapes
with the production dispatch threshold gives 56,979 pair GEMMs per slot, before
other contractions. The existing ordinary-seeded VJP uses 90 compensated GEMMs
per same-spin pair or 88 per opposite-spin pair. Each specialized VJP uses three.
For 133 same-spin and 143 opposite-spin pairs per slot, the two slots remove
47,452 calls and approximately 5.59 trillion contraction summands. These are
schedule counts. Same-card timings for the complete request remain to be measured.

The emitted host kernels were compiled and compared against the original joint
VJPs with an ordinary-only seed, and against directional finite differences of
the conventional DF-MP2 formulas for both spin cases. Complete device
qualification still requires the compensated path, the separated force
components and the registered Richardson force checks on CH₂O₃.
