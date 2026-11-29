# Decision: admit CPU Auto for scalar-ECP PBE DF-J forces

Status: implemented
Date: 2026-11-29

## Problem

The native CPU owner already qualifies strict-FP64 PBE DF-J forces with a
scalar-ECP one-electron Hamiltonian when callers request explicit CPU density
fitting. The equivalent CPU `density_fitting="auto"` context was rejected by
the Python system-admission check and separately excluded from the native Auto
force policy, despite Auto resolving to the same CPU DF-J provider for this
model.

## Decision

Admit Auto only for CPU FP64 PBE RKS/UKS with an explicit ECP-free auxiliary
basis, and only after native preparation proves that Auto resolved to the CPU
full-range Coulomb-only density-fitted Fock build. Reuse the existing streamed
CPU fitted-gradient and scalar-ECP response owners. Keep all other ECP Auto
models, fitted exchange, corrections, higher derivatives, and CPU ECP host
capacity promises closed.

## Rejected alternatives

- Admitting all CPU Auto ECP models at the Python layer would pass unqualified
  models through to lower layers and weaken the fail-closed boundary.
- Treating a user request for Auto as proof of DF-J would leave provider choice
  implicit. Admission instead reads the resolved native Fock build and the live
  endpoint tests assert the prepared provider identity.
- Extending CPU ECP resource-budget promises is unnecessary for this slice; the
  existing streamed derivative path and ECP workspace check remain in force.

## Invariants

- The scalar ECP remains in the orbital one-electron Hamiltonian and its
  derivative; only Coulomb J is fitted.
- Require strict FP64, CPU backend, PBE semilocal terms, no K/corrections, and an
  ECP-free explicit auxiliary basis.
- Do not add CUDA, budgeted, hybrid, nonlocal, or second-order coverage.

## Evidence

- At the exact #3220 baseline tree `0c7bd9401ac4fbcb81016ef1abaabfa87b9aed9b`,
  the explicit CPU PBE-RKS ECP endpoint passed its independent PySCF DF-J force
  oracle, while substituting Auto raised before native execution.
- The all-electron Auto PBE-RKS force control passed its independent PySCF
  response oracle and proved the live native provider was density-fitted J with
  no exchange.
- The expanded ECP endpoint parameterizes both `cpu` and `auto`, checks live
  J/K provider provenance, compares energy and forces to PySCF with moving-grid
  and auxiliary-basis response, and retains displaced-geometry/replay checks.
- Negative tests keep CPU Auto scalar-ECP LDA and PBE0 fail-closed.

## Consequences

The Python adapter no longer blocks a qualifying Auto request before system
construction. Native preparation remains the authority on the resolved DF-J
provider and performs the existing ECP workspace bound before creating fitted
providers. No resource budget or CUDA policy changes.

## Revisit when

Consider broader model or resource coverage only with method-specific resolved
provider proof, an independent complete force oracle, and matching exact-cap /
byte-short gates for any newly promised budget.

## References

- [CPU PBE DF-J ECP force decision](2026-11-25-cpu-pbe-df-j-ecp-first-forces.md)
- `tests/python/test_ecp_stationary_cpu.py`
