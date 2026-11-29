# Decision: Native Prepared-Batch Retry Disposition

Status: implemented
Date: 2026-11-29

## Problem

Prepared precision batches selected fallback eligibility in Python by combining
the budget-Fock flag with each candidate item's native status. That left an
important failure boundary outside the precision execution owner.

## Decision

Use a versioned native typed query to map candidate status and retry policy to
`VALIDATE`, `RETRY_FP64`, or `PRESERVE_FAILURE`. Only a numerical failure under
the budget-Fock policy receives the bounded strict retry. Unknown policy/status
inputs and missing query symbols fail closed. The existing native schedule still
owns candidate/auditor order; candidate and auditor seed leases remain separate.

## Rejected alternatives

- Retrying every failed status could mask allocation and invalid-input failures
  and allocate an unnecessary second owner.
- Keeping the status/policy matrix in Python would preserve the split ownership
  that prompted this migration.

## Invariants

- Non-success statuses other than numerical failure preserve the original item
  and do not create a replacement owner.
- Missing native candidate-action protocol is rejected before fleet preparation
  or execution.
- Candidate and auditor seeds remain independent; no candidate/auditor state is
  exchanged by this decision query.
- The action query performs no solve, allocation, or observable qualification.

## Evidence

Native C++ and Python contract tests pass (439 passed, 25 subtests) for success, eligible
numerical retry, resource/input/nonconvergence preservation, malformed status
refusal, and missing-symbol refusal. A source-matched CPU prepared H2/STO-3G
energy/force endpoint compared against independent PySCF RHF gives an energy
absolute error of `1.132183e-10 Eh` and maximum force absolute error of
`1.271439e-9 Eh/bohr`, within `1e-8 Eh` and `1e-7 Eh/bohr` gates. The native
library source identity is `bbf433c4dbb6d9bf553301da09442ee9e071d97e3afe037eb8df02143e78804a`;
the output is recorded in `qualification/endpoint-e-f-cpu-final.log`. The
endpoint receipt is CPU-only; this patch makes no GPU execution claim.

## Consequences

Prepared precision batches require the candidate-action native symbol. An older
or mismatched library fails before fleet work rather than falling back to a
Python status policy.

## Revisit when

The native candidate-action query is folded into a future versioned execution
receipt that preserves the same fail-closed status distinction and bounded retry.

## References

- `python/generativeqc/_precision_batch.py`
- `src/runtime/precision_execution.hpp`
- `docs/user/application_precision.md`
