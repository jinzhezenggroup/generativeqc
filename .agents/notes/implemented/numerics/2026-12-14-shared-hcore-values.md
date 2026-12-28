# Decision: Share one-electron values across energy and derivative requests

Status: implemented
Date: 2026-12-14

## Evidence

The valence plus complementary space of the quadruple-zeta C2N2
example has 776 basis functions. A nuclear-attraction rounding
difference of 3.55e-14 hartree in AO space became 1.35e-7 hartree
in the weakly conditioned complementary subspace. Requesting ERIs
also changed the one-electron recurrence, breaking the integral
contract for the same geometry.

## Implementation

Use the existing FP64 Helgaker value path through angular momentum
six with or without ERIs. In both energy and gradient requests,
accumulate the nuclear potentials in the radial table before the
AO contraction. Accumulate derivatives per nucleus as before.
Reuse the derivative table for the values except when its extra
order crosses the Boys series switch. In that interval regenerate
the value table at its original order. Keep the separate relativistic
operators and the independent Jet oracle available.

The original ERI storage and higher-order quartet fallback still
require their own allocation and coordinate preparation. Do that
independently of the one-electron path.

## Checks

Compare the s/d/f values and derivatives with RawSource and its
signed displacements. Check exact equality of the two value paths
at the order-12/13 Boys switch for a spherical i shell. The C2N2
replay gave identical Hcore values in both modes, with the original
energy-only matrices and all derivative entries unchanged. The
projected matrix difference alone does not measure a force error.
Retain the separate molecular finite-difference and timing gates.
