# Decision: Use symmetry-packed FP64 Coulomb ERIs for WASM

Status: implemented
Date: 2026-11-29

## Problem

The browser's 512 MiB linear heap cannot hold a dense exact AO Coulomb tensor
for even moderately sized polarized bases. Cartesian B3LYP/6-31G(d) benzene
has 102 AOs: 108,243,216 FP64 slots (826 MiB), and the dense preparation fails
before SCF even with analytic forces disabled.

## Decision

In the WASM CPU prepared Fock owner, use the existing eightfold orbit store
and streamed contraction for full-range value-only exact builds through f
once the dense Cartesian equivalent exceeds 64 MiB. Bound retained values at
320 MiB; the rest of the heap is not reserved by this store. The Cartesian
sink shares the dense producer's canonical shell components, and spherical
values reuse the existing shell-local projection. The public native opt-in
packed path retains its spherical contract. Stationary KS analytic gradients
can reuse this value source; providers that require dense derivative panels
do not select it.

## Evidence

Benzene with planar radii 1.397/2.479 Å, B3LYP grid level 3, restricted spin:

| Cartesian basis | Orbit values | WASM energy (Eh) | Energy-only time | WASM heap after job |
| --- | ---: | ---: | ---: | ---: |
| 6-31G(d) | 13,799,631 | -232.2485589966 | 126 s | 139 MiB |
| 6-31G(d,p) | 26,357,430 | -232.2581353516 | 201 s | 254 MiB |

Node WASM endpoint on the development host, one module per job. PySCF 2.14.0
Cartesian B3LYP grid level 3 energies differ by less than 1.5e-7 Eh. The first
carbon's x force with 6-31G(d) differs by 4.6e-7 Eh/bohr; that energy-plus-force
endpoint took 201 s. Chromium smoke also verifies converged 6-31G(d) benzene.

## Consequences and revisit condition

Packing does not reduce canonical integral generation work and does not make
arbitrarily large systems fit. A screened shell-direct exact J/K owner would
be a separate schedule for jobs beyond the packed budget. Raising the WASM
heap cap alone would retain the dense quartic allocation and move the failure
to the next molecule or memory-constrained browser.
