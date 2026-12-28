# Retain low words while forming the full-rank RI whitener

Status: implemented
Date: 2026-12-14

## Problem
The inverse-Cholesky retry accumulated compensated dot products but
rounded each pivot and quotient immediately. A subsequent Schur complement
can lose most of its significant bits in nearly parallel auxiliary bases.
The same loss occurs in a triangular solve if rounded entries are reused.

## Decision
Retain two FP64 words for the lower factor and one temporary column per
worker. Apply a residual correction to square roots and quotients. Round
each output once at the public FP64 boundary.

## Rejected alternatives
A looser derivative tolerance would mask the effect. Replacing weighted
integral derivatives with extended precision changed the asymmetric AlH3
force by less than 1e-13 Eh/bohr and did not address this error.

## Invariants
Keep the existing rank, residual, conditioning and retry policies. Retain
the symmetric eigenvector path for well-conditioned metrics.

## Evidence
The native 3529 regression checks a two-dimensional triangular inverse
with exact last row (-16384, 16384). The asymmetric AlH3 Richardson error
at steps 0.001 and 0.002 bohr fell from 1.45e-8 to 1.45e-9 Eh/bohr on the
scalar host build. This test does not establish GPU endpoint accuracy.

## Consequences
Only the inverse-Cholesky retry incurs an additional 8 n² bytes for the
lower factor and 16 n bytes per worker (at most 16 workers).

## Revisit when
Reassess costs if larger auxiliary spaces routinely take this branch.

## References
See tests/native/test_f12_3529.cpp for the pivot and molecular checks.
