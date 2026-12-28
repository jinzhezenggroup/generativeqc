# Decision: Separate CABS subspace and vector derivatives

Status: implemented
Date: 2026-12-14

## Problem

Orthogonal rotations of retained CABS columns leave a scalar molecular
F12 contraction unchanged. For an individual eigenvector the derivative
contains a reciprocal eigenvalue gap. This can amplify floating-point
noise from an invariant contraction into a significant force.

## Decision

Use the subspace derivative for canonical RHF and UHF molecular energies.
In HF+CABS the singles solution rotates with its Fock blocks. In MP2-F12
and CCSD-F12b the auxiliary indices are contracted and the denominators
refer to orbital-basis orbitals. The derivative along any skew generator
must vanish, so C^T bar_C must be symmetric. Check this identity before
using its symmetric part. Keep the individual-vector derivative available
for general seeds.

## Rejected alternatives

Discarding all small adjoints breaks linearity. Increasing the gap floor
would affect arbitrary resolved eigenvectors and still amplify roundoff
for pairs just beyond the new floor. Changing the rank would change the
energy being differentiated.

## Invariants

Keep the strict Fock symmetry test and rank rule. Preserve the derivative
of the retained space into the discarded space, including its spectral
denominator, as described in the [projector decision](2026-12-14-cabs-subspace-response.md).

## Evidence

At the tetrahedral SiH4 geometry the Q-level HF+CABS adjoint had a maximum
skew of 1.74e-16 and a spurious rotation term of 7.21e-9 hartree/bohr.
Native 3531 reproduces the amplification on a two-column example. It
also checks rejection of inconsistent scalar derivatives, the resolved
vector response, and finite differences at fixed full and reduced rank.

## Consequences

A scalar owner with a non-invariant adjoint fails explicitly. A model
that selects individual CABS columns must use the vector response.

## Revisit when

Re-evaluate invariance for a different auxiliary truncation or a
functional with an explicit dependence on particular CABS eigenvectors.

## References

See src/posthf/f12_cabs_response.hpp and tests/native/test_f12_3531.cpp.
