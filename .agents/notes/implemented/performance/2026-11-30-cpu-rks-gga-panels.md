# Decision: Bound restricted GGA quadrature with tile-local CPU matrix products

Status: implemented
Date: 2026-11-30

## Problem and decision

The generic restricted semilocal GGA evaluator repeatedly contracted AO
density pairs and potential contributions point by point. Reuse the
unrestricted panel algebra and retain only one extra FP64 tile. Evaluate
`Phi D` when the density is exactly symmetric; keep the established pair sum
near a density cancellation or for a density only symmetric to the admission
tolerance. Reuse the same storage for the weighted jet, and assemble the
potential as `Phi^T W + W^T Phi`. The grid, weights, functional, exact exchange,
and precision are unchanged. The legacy PBE-specific integrator and other
ingredient masks are outside this change.

Select the panel only on sufficiently large tiles with a verified matrix
provider. Native uses the linked OpenBLAS path; WASM can use its statically
linked LP64 provider without identifying it as OpenBLAS. Absence of a provider
or inability to allocate the optional scratch leaves scalar quadrature
available. Charge the same bounded panel extent (at most 8 MiB) in the host KS
inventory, including the already-existing unrestricted path.

## Evidence

Native fixed-density B3LYP tests compare energy, charge and every potential
element between tile schedules, including a density symmetric only within
tolerance. The energy's finite difference independently checks the potential.

Native CLI, one OpenBLAS thread, asymmetric CO₂ at z = 0, 1.18, -1.16 Å,
Cartesian B3LYP/6-31G(d), grid level 3: complete energy and analytic forces
took 7.74 s before and 4.66 s with panels. Both took 14 SCF iterations and 16
physical Fock builds over 42,282 grid points each. PySCF 2.14.0 independently
agrees within 1.0e-7 Eh and 1.2e-5 Eh/Bohr. The native schedule-to-schedule
force difference is below 8e-13 Eh/Bohr. This is an endpoint measurement on
one host, not a claim for every grid, BLAS, or basis.
