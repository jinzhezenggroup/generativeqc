# Decision: follow the integer UKS occupation through physical closure

Status: implemented
Date: 2026-12-01

## Problem

In #1002, the LANL2DZ BrH+ and IH+ LDA-UKS pi-hole cases repeatedly
changed their beta occupation and exhausted the ordinary 200 iterations.
This is distinct from the near-machine tie in the historical OH check:
the converged halogen states have a virtual beta orbital below the
highest occupied beta orbital, not a zero-gap physical eigenframe.

## Decision

Leave the ordinary Aufbau path alone until a small nonzero frontier gap
coincides with repeated density jumps large relative to the residual. A
stationary supplied seed can identify such a jump on the first step.
Discard the incompatible proposal and clear Pulay history at the switch;
rank trial eigenvectors by their populations in the current integer spin
projector, `c^T S D S c`. Use the same selection on the *unshifted*,
unextrapolated physical Fock in final closure and when preparing the final
orbital frame. Keep pairs of physical eigenvalues and eigenvectors intact;
each spin lists occupied columns first and keeps energy order within each
block. Waive Aufbau ordering across those two blocks only when the solve
actually followed a root. Shifted proposals alone do not authorize that
exception. The numerical zero-gap OH gauge and the ordinary HF validator
retain their previous rules.

## Invariants

Occupation tracking cannot authorize a state by itself: energy, density
change, spin traces, idempotency, physical commutator and canonical-frame
gates are unchanged. GPU ranking uses resident scratch, not a host round
trip. No fractional occupations, element-specific selection, or separate
trajectory is cached; only the accepted physical seed is warm-replayable.

## Evidence

`tests/python/test_uks_root_following.py` checks both cations and a
nondegenerate BrH- control on CPU and Slurm CUDA. The same-state oracle
rebuilds ECP/JK/XC using PySCF on the exact native quadrature and converges
the matched root independently. BrH+ can select different stationary pi
orientations on CPU and CUDA: compare each returned integer determinant to
its own independent reference rather than requiring cross-root equality.
`generativeqc_ks_cuda_tests --hydroxyl` isolates the strict historical OH
LDA and PBE controls with their independent CPU operator checks.

## Revisit when

If a solver reaches a truly degenerate physical occupied/virtual block that
needs an exported frame, qualify a rotation within that eigenspace rather
than introducing a fixed AO or molecule-specific tie-break. A variational
ensemble would be a different explicitly selected state contract.
