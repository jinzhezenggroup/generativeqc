# Decision: Use the tight RHF commutator target in focal calculations

Status: implemented
Date: 2026-12-14

## Problem

On a diffuse closed-shell anion, the high-cardinal ordinary MP2 energy
is sensitive to the final orbital rotation even if the change in HF
energy rounds to zero. The analytic force is evaluated at stationarity.
Signed energy differences can therefore fail at a step of 0.0008 bohr.

## Decision

Map the default F12 RHF density setting to a 1e-12 maximum absolute
orthonormal commutator. Keep the existing lower and upper bounds,
check the physical Fock after canonicalization, and use the same
criterion on centers and displacements. The open-shell mapping is
unchanged. Opt-in diagnostics separate the high-cardinal MP2 and
explicit correlation energies and expose the terminal RHF residual.

## Evidence and tradeoffs

An independent seven-geometry ordinary DF-MP2 replay on N3- with a
quadruple-zeta overlap condition number of 3.23e6 compared signed
steps of 0.0016 and 0.0008 bohr. The absolute extrapolated force error
fell from 1.78e-8 to 4.23e-10 hartree/bohr on tightening the residual
from 1e-11 to 1e-12. This is an orbital sensitivity check. Full focal
energies and their derivatives require separate validation.

A tight solve can take extra DIIS steps. The native displaced water
test compares canonical energies with the explicit tight setting.
Continue to reject nonconvergence and preserve the Fock skew and
force tolerances when tuning the solve.
