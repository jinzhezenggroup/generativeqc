# RHF DIIS after an unsuccessful canonicalization

Implemented on 2026-12-22. This refines the direction policy of the
[recovery decision](2026-12-21-ccsd-device-rejection-and-scf-restore.md).

## Why

A same-device closed-shell BCl₂F comparison exceeded the energy
gate in two focal totals. A low-order reproduction isolated the Q-slot
DF-HF discrepancy of -6.82121e-13 Eh without running CCSD. On steps 21 and
22 the trial checks failed. The old solver implicitly used the last scratch
orbitals to form the next direction. In this case they were an occupied
block rotation. A full diagonalization may instead change the occupied space.

## Decision and limits

Leave the physical iterate, true residual, energy and all convergence tests
alone. After a rejected *block* rotation only, form the next direction from
the current Fock matrix and an explicit copy of the rotated occupied columns.
Check density agreement using a roundoff budget proportional to the dot
product length and the maximum diagonal of the current density. Also check
energy agreement and finiteness. Any doubtful rotation keeps the original
direction. The open-shell solver, the second-order solver and the DD106
recovery path retain their existing policies.

The alternative of using the last scratch buffer could mix roots. Using
the unrotated representation on all rejections changed the Q trajectory
on a fixed-input CPU control. With the guard, both T and Q match the
production solver's CPU traces, including one rejected Q step and identical
final occupied coefficients. The 3528 controls reject a root swap, off-diagonal
drift and nonfinite matrices. The CPU control does not certify GPU accuracy,
stability or throughput. Require the full paired tests against the live
baseline and revisit this policy if new frames show numerical drift.
