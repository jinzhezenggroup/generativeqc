# Decision: Admit fitted open-shell CPU CBS through the native transaction

Status: implemented
Date: 2026-11-29

## Problem

Sequential native CBS already owns component grouping, execution, diagnostics,
and atomic composition for conventional CPU workflows. Correlation-fitted
open-shell CPU workflows otherwise remained on a Python component loop even
though their UHF, UMP2, and UCCSD(T) descriptors use the same native owners.

## Decision

Route only unrestricted CPU CBS with explicit correlation-fitting auxiliaries,
a conventional UHF reference, and no external host `ResourceBudget` through the
existing sequential native CBS transaction. Use each schedule group's validated
auxiliary system descriptor; retain detached variable-length precision
diagnostics and publish only the complete native composition. Preserve the
existing conventional CPU admission predicate independently.

## Rejected alternatives

- Keep the fitted case in the Python component loop: this leaves execution and
  resource lifetime split across callers despite the native schedule contract.
- Enable restricted fitted CCSD(T), fitted HF references, or external host
  budgets without separate method and resource qualification.
- Change CUDA fitting admission or add a Python callback into native component
  execution.

## Invariants

- CPU fitted CBS is limited to UHF/UMP2/UCCSD(T) with conventional UHF; fitted
  references, restricted workflows, and external host budgets remain unadmitted.
- Existing per-group convergence and correlation-memory options flow unchanged.
- Auxiliary system handles are destroyed before their context, and diagnostics
  are detached before native result release.
- A failure cannot publish partial scientific outputs or trigger a Python
  fallback calculation.

## Evidence

The focused acceptance test compares fitted component and composite energies
against independent PySCF calculations and analytic forces against finite
differences of independent PySCF composites. It also forbids Python component
dispatch and checks the unsupported restricted and fitted-reference cases.

## Consequences

This shares the native transaction's lifetime and atomic-publication behavior
with a bounded fitted CPU domain. Other fitting modes remain on their previous
paths until independently qualified.

## Revisit when

Restricted fitted CCSD(T), fitted HF references, external host resource-budget
ownership, or CPU/GPU parity have explicit descriptor, lifetime, and independent
oracle qualification.

## References

- Issue #2227, R6 native CCSD(T)/CBS orchestration.
- PR #3226's conventional CPU admission predicate remains a separate selector.
