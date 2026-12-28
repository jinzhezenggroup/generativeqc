# Decision: Scale the canonical gap guard locally

Status: implemented
Date: 2026-12-14

## Problem

The rounded tetrahedral SiH4 reference has a high-energy triple of virtual
orbitals. Two DF-RHF solves had almost identical energies while the absolute
1e-10 hartree gap test selected different pairs inside the triple. Dividing
roundoff in an orbital adjoint by a gap of this size can contaminate forces.

## Decision

Refine the gap rule in [the Fock pullback](2026-12-14-fock-seed-projection.md).
Use the existing 1e-10 floor in hartree and a relative test of 1e-10 against
the larger of the two absolute eigenvalues. Apply it within occupied and
virtual blocks of the same spin. Keep the non-invariance exception and
avoid any amplitude cutoff for separated orbitals.

## Rejected alternatives

A global spectral radius would let deep cores suppress resolved valence
rotations. Thresholding the antisymmetric seed destroys additivity.
Point-group averaging of the final force could conceal real distortions.

## Invariants

This changes only the intrablock eigenvector derivative. Occupied-virtual
response still goes through CPHF. Energy evaluation, CABS rank selection,
retained-to-discarded response and the physical Fock skew check are unchanged.

## Evidence

On the archived SiH4 triple-zeta geometry the native host reference has
virtual gaps of 1.054e-10 and 1.336e-10 hartree near 4.749 hartree. An
independent solve gives both below 1e-10. Native 3531 covers that multiplet,
a distant core, non-invariance and linear scaling for a resolved pair.

## Consequences

The small-gap rule assumes invariance in unresolved blocks. It does not
provide a general analytic continuation across a physical level crossing.

## Revisit when

Revisit the resolution model for functionals that require individual
orbital derivatives inside a degenerate shell or a different energy zero.

## References

See src/posthf/f12_canonical_response.hpp and tests/native/test_f12_3531.cpp.
