# Decision: Admit explicit CPU PBE0 fitted J/K for scalar ECP forces

Status: implemented
Date: 2026-11-29

The existing CPU prepared owner differentiates full-range fitted J and K,
including auxiliary-center and metric motion, while the orbital one-electron
owner differentiates the scalar ECP. Reuse this composition rather than adding
an ECP-specific fitted exchange implementation. PBE0 admission checks the
native PBE family and exact 25/75/100 exchange/semilocal coefficients, explicit
FP64 CPU fitting, explicit ECP-free auxiliary input and the existing streamed
s/p/d/f limits. It does not claim a shared host lease for fitted exchange.

`test_native_cpu_ecp_pbe0_fitted_jk` requires both native Fock terms to be
fitted and compares both spin channels and representations with independent
PySCF fitted gradients including grid and auxiliary response. Before the
cutover the same systems were rejected at native preparation. A semilocal
DF-J receipt does not qualify a different exchange mixture or derivative order.

Refs #2227 (R1).
