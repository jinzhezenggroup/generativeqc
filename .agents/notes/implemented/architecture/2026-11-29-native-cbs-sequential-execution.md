# Decision: Execute scheduled CBS groups in one native transaction

Status: implemented
Date: 2026-11-29

## Problem

The native extrapolation, schedule, same-reference component executor and
composer existed independently, while the Python facade still owned the
group-by-group execution loop. Direct C ABI callers had no operation that could
tie those existing owners into one sequential lifetime and publication boundary.

## Decision

Add `generativeqc_cbs_execute_v1` as a CBS-specific orchestration API. It accepts
the existing schedule inputs and one validated system plus primary method
descriptor per unique basis group. It recomputes the native schedule, checks the
provided descriptors against its primary methods/fitting modes, prepares each
group in an isolated context, calls the existing component executor, detaches
available diagnostics, destroys that owner, then invokes the existing native
composer. Scientific result buffers are copied only after all groups and
composition succeed.

The Python facade uses this transaction for conventional CPU RHF/UHF workflows
without an external `ResourceBudget`. It leaves CUDA, fitted, and externally
resource-budgeted facade calls on the established group path. The C result
retains variable-length precision-work rows until explicit release; Python
copies and decodes every row before releasing the native result.

## Invariants

- The transaction does not add a solve, method equation, Python callback, or
  fallback backend; method descriptors retain their existing convergence and
  numeric budget semantics.
- One group owner exists at a time. It is destroyed before the next group is
  prepared, including error paths.
- Groups must represent the same geometry, charge, spin, AO representation and
  scalar ECP Hamiltonian. Basis identity and basis-family consistency remain
  caller attestations.
- The API only exposes domains selected by the existing native schedule and
  ordinary preparation; it does not qualify RKS or expand DF admission.
- Failures leave both result descriptors and caller force blocks unchanged.
- Primary correlation, MP2 companion, CC, SCF, precision and initial-guess
  diagnostics are copied separately before owner destruction.
- CPU facade cutover preserves native per-group convergence and correlation
  memory budgets. It does not replace externally budgeted, CUDA, or fitted
  orchestration.
- Variable-length precision-work rows are never truncated to fit a fixed
  facade record; native ownership remains until Python copies all rows and
  releases the result.

## Consequences

Direct native callers and admitted conventional CPU Python callers can run a
complete scheduled CBS transaction without a Python solve loop. Python still
owns basis-specific validation and descriptor construction and translates the
detached native receipt into `CBSResult`. CUDA, fitted, and external
`ResourceBudget` paths retain the established Python grouping pending their own
complete execution and diagnostic qualification.

## Evidence

`generativeqc_cbs_execute_tests` exercises real CPU component execution,
energy-only and force publication, group cleanup/recovery and failure
atomicity. `test_direct_native_transaction_against_independent_oracle` and
`test_native_unrestricted_cbs_transaction_against_pyscf` drive the C ABI
directly for restricted and unrestricted groups, comparing RHF component
energies/forces and UHF component energies with independent PySCF references.
