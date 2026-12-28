# Share the correlation response within a focal MP2-F12 basis

Status: implemented

Date: 2026-12-15

## Problem

For a focal calculation with component forces, each independent MP2-F12 basis
used three response solves. The CABS singles, ordinary MP2 and explicit
correction each traversed the same orbital and fitting response. The focal
output only uses the sum of the last two forces. On a large open-shell
geometry the upper of the two low-order bases alone took 1,233 s. This
includes integral construction, so a reduction in response solves does
not predict the time saved.

## Decision

For a fixed determinant and basis the pullback is linear in the cotangent.
Add the two correlation cotangents in place, release the unused storage and
pull back once. Keep CABS singles separate so the HF and correlation CBS
weights can differ. No subtraction of the HF+CABS force from the molecular
total is required. Each basis and spin reference still has its own response.

Standalone MP2-F12 callers retain the original decomposition. A shared
primary and CCSD slot retains the split quantities required for the CCSD
increment. The weighted total-only path already contracts a single seed and
keeps its existing behavior. The public component names and units are unchanged.

## Validation

The native focal regression compares the per-basis HF+CABS and MP2-F12
correlation forces against standalone split calculations for frozen-core
water and its cation. The same comparison is enabled for CUDA builds.
Independent displaced energies test the sum directly. Measure device
performance and verify the full set of extrapolated energy and force
components before promoting the change.
