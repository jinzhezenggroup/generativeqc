# Decision: Project symmetric Fock seeds and preserve resolved orbital rotations

Status: implemented
Date: 2026-12-14

## Problem
The molecular RHF forward path symmetrizes the extended Fock matrix and
forms exchange as a Gram matrix. Passing skew cotangents into a fit solve
can amplify roundoff even though these seeds represent zero differential.
A separate relative cutoff on the magnitude of an orbital seed could drop
resolved rotations in a single component but retain them in a weighted sum.

## Decision
Apply the adjoint of each symmetry projection before the RHF fit pullback.
Both spins use the same canonical occupied and virtual orbital rotation rule.
For spectrally resolved pairs retain the entire antisymmetric seed divided
by the orbital gap. Keep the non-invariance error at unresolved gaps.

## Rejected alternatives
Relaxing the forward skew check would hide real loss of precision.
A smaller seed cutoff still makes the derivative nonlinear in its input.

## Invariants
Occupied to virtual rotations remain in the coupled response solve.
Skew Fock seeds have zero pullback. Do not project the orbital response
seed itself onto symmetric matrices.

## Evidence
Native 3530 includes the skew null direction. Native 3531 checks the
response to a 6e-14 seed across a 2e-6 orbital gap, linear rescaling,
and both invariant and non-invariant degenerate inputs. These tests check
local algebra. Molecular derivative accuracy requires a separate comparison.
