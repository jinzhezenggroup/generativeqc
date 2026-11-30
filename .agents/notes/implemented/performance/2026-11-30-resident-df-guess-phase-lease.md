# Decision: lease resident DF guesses from the remaining phase budget

Status: implemented
Date: 2026-11-30

## Problem

The [previous resident admission](2026-10-13-resident-df-guess-budget.md)
stopped at 4 GiB even with additional memory explicitly available. A real
666-AO, 2,248-auxiliary cc-pVTZ alkane requires 6,465,026,696 bytes according
to the resident estimate. With a 16-GiB phase budget, the old preflight
rejected it before the SCF implementation could consider the fitted guess.

## Decision and invariants

Start with the existing 512-MiB preview and grow to at most the caller's
phase budget after correlation-auxiliary metadata and retained caches. The
preview remains allocation-free and may not admit streamed factors. Checks
on topology, identity, work and the one 32-cycle attempt remain in force.
Only a validated detached density seeds the exact four-center RHF. Neither
fitted orbitals nor Focks reach the correlated calculation. Allocation,
nonconvergence and failed seeded refinement retain their bounded cold
fallbacks.

The existing host policy probe exercises exact admission at 5 GiB and
refusal with one fewer byte, using stubbed planners in the same test process.
The actual molecule is a manual qualification, not a required CI test.

## Evidence and limitation

The same allocation-free CUDA preparation planner refused the 666-AO
fixture at 4 GiB and admitted it at 8 GiB, both with a 16-GiB caller budget.
On RTX 5090 (Slurm 12591), the admitted preliminary DF solve converged in
14 cycles and proceeded to the exact Direct RHF. The strict Direct arm had
not published a reference by the 35-minute limit. An independent PySCF
reference converged, but there is no full native timing or numerical
comparison for this fixture. Do not interpret the preflight or preliminary
convergence as evidence of a speedup.
