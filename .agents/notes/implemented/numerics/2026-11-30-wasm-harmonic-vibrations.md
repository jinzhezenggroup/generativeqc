# Decision: Browser harmonic modes from native analytic forces

Status: implemented
Date: 2026-11-30

## Problem
The browser needs normal modes at an input or optimized geometry. The native
Python harmonic consumer accepts a supplied Hessian, but is not installed in
the WASM Worker. A CPU analytic Hessian endpoint is not offered uniformly for
all the methods with analytic forces in the browser.

## Decision
Use a symmetric central difference of native analytic forces at ±0.005 Bohr.
Evaluate the input geometry for a single point or the final returned geometry
for optimization. Each displaced calculation has its own prepared plan and
does not replace the undisplaced orbital snapshot. Report progress in displaced
force evaluations and keep the base result if the optional analysis fails.
The mass-weighted complement uses three translations plus the numerically
ranked rotations, not an eigenvalue-order cutoff. The browser uses abridged
CIAAW weights and the same 2022 CODATA conversions as the supplied-Hessian
Python consumer. Report vibrational-only thermochemistry; do not silently
drop imaginary or ≤1 cm⁻¹ modes to make the partition function finite.

## Invariants
Do not change method, basis, grid, geometry, or FP64 precision in displacement
evaluations. Preserve negative frequencies, and label visual displacements
and playback speed as illustrative. A preview must not mutate the editor.
Numerical allocation for dense analysis has its own 16 MiB modeled budget;
this is not the total electronic calculation memory.

## Evidence
The direct WASM smoke compares against PySCF 2.14.0 analytic RHF/STO-3G
Hessians with equivalent masses, including linear H2, nonlinear water,
stretched H2 with an imaginary mode, and monatomic He. On these cases,
nonzero mode frequencies differ by at most 0.109 cm⁻¹; sign-invariant
mass-weighted overlap exceeded 0.9999. The smoke also exercises PBE forces,
temperature dependence, and orbital retention. The served-package Chromium
smoke verifies animation changes the canvas and returns to the optimized frame.

## Consequences
Opt-in cost is six extra reconverged force evaluations per atom. No IR or
Raman intensities, isotope edits, or full molecular thermochemistry are implied.
Opt-in displacements use the in-heap and recompute ERI paths, not a shared
mutable disk scratch file across geometries.

## Revisit when
An analytic Hessian owner is qualified in WASM on a comparable method/basis
domain, or benchmark evidence supports preserving caches across displacements.

## References
- `python/generativeqc/vibrations.py` (rigid-mode and unit conventions)
- `examples/web/vibration-smoke.mjs` (reference values and UI contract)
- [Stationarity gate for browser thermochemistry](2026-12-01-wasm-thermochemistry-stationarity.md)
  supersedes the reporting rule and force evaluation count above.
