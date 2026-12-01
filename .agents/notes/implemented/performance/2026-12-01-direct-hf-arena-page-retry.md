# Decision: shrink Direct HF task pages on arena refusal

Status: implemented
Date: 2026-12-01

## Problem

An arena refusal retried a page of at most eight million descriptors. It
could not recover at all when the preferred page already held fewer descriptors,
even though a smaller exact page and all mandatory storage could fit.

## Decision

Keep the preferred page on the ordinary path. Before upload or capture, a
streaming calculation without an exported reference may successively halve
its scratch page if the arena allocation fails. Check the complete arena and
validation record against the active ledger before each allocation. The page
floor leaves a slot for every class that could need one, subject to the
original capacity. Recompute class slices only for the admitted page.

## Invariants

The page is a tiling parameter, not a limit on enumerated quartets. This does
not change force ownership, screening tolerances, or exact overflow replay.
Unrelated CUDA errors and insufficient mandatory storage still fail. The
exported physical reference keeps its original fixed-layout capacity contract.
This is not a resource quote for the solver, CUDA provider, or entire fleet.

## Evidence

On RTX 5090, two opt-in Direct HF fixtures (24 and 42 AOs) converged with both
half- and quarter-size pages under the active allocation ledger. All 72 force
components agreed with the full-page control to within 3.9e-15 Eh/bohr;
energies agreed to within 1.5e-14 Eh. A one-byte budget refused both fixtures
without retaining a charge. No required CI work was added.
