# Decision: Verify stationarity before reporting browser thermochemistry

Status: implemented
Date: 2026-12-01

## Decision
Use the analytic forces at the actual central geometry, independent of how
it was supplied, and the geometry optimizer's maximum atomic force criterion
(default 3e-4 Eh/Bohr). Positive projected curvature alone does not establish
stationarity. Keep the projected modes for nonstationary geometries, but label
them as curvature and do not report a harmonic partition function. Retain the
existing imaginary/soft mode gate. The isolated atom is trivially translation
invariant and has no internal modes.

## Evidence and cost
In PySCF 2.14.0, RHF/STO-3G H₂ at 0.74 Å has a positive 5039.894 cm⁻¹
stretch but a 0.0276796 Eh/Bohr central force. At 0.71222985 Å the force
is below 1e-7 Eh/Bohr and the stretch is 5480.768 cm⁻¹. The WASM smoke
tests both single points, while the browser smoke also checks an optimization.
Non-monatomic vibration analyses add one central analytic force evaluation;
the finite-difference Hessian, displaced evaluation count and orbital snapshot
are unchanged.

## References
- [Original browser vibration design](2026-11-30-wasm-harmonic-vibrations.md)
- `examples/web/vibration-smoke.mjs`
