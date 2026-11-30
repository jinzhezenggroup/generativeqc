# Decision: Native audit-seed capture eligibility

Status: proposed
Date: 2026-11-29

## Problem

Prepared precision execution already asks native code how a retained audit seed
is disposed before an audit. Python still separately decides whether a
successful regular audit should attempt to stage a replacement seed, based on
the audit role and the warm-update setting.

## Decision

Use a required typed native query for capture eligibility. Its facts are the
independent endpoint role, successful completion, and the existing
warm-start-update setting. It returns RETAIN only for a successful regular
audit with updates enabled. Python continues to perform identity checks,
budget admission, snapshot transport, and ownership of separate candidate and
auditor histories.

## Rejected alternatives

- Folding capture into the existing pre-solve disposition query would require
  supplying an outcome that does not exist until after the solve.
- Treating capture as an unconditional side effect of every successful audit
  would change explicit update behavior and could overwrite history after
  fallback verification.
- Making snapshot staging native would conflate policy with existing bounded
  resource admission and snapshot ownership.

## Invariants

- Fallback verification is cold and never replaces regular audit history.
- Disabled warm-start updates preserve the existing history behavior.
- Budget, `MemoryError`, and supported-domain `NotImplementedError` refusals
  keep the complete successful audit and skip optional retention.
- Missing or inconsistent native policy support fails closed before prepared
  fleet work or before publishing the audited item.
- Native policy owns no arrays, lease, solver, or result cache.

## Evidence

Qualified on the isolated tree based on #3230 head
`1cc632bbe098fc7ddbb7a55a667ffce79891ec37`. A Release CPU CMake build linked
the complete native library and `generativeqc_precision_execution_tests` with
`sccache 0.16.0`; the native test executable passed. The exact library SHA-256
was `856616e1c4be723059ad4757d25d66e5f8a241837db77a4c9fb95ca759b31de7`.

The new/changed Python policy cases passed (`15 passed`), including all role,
success, update, malformed-fact, missing-symbol, inconsistent-receipt,
prepared-fleet transport and fallback-isolation cases. Native API-contract and
runtime-ownership checkers, Ruff check/format and `git diff --check` passed.

An independent CPU RHF/STO-3G H2 endpoint at z = +/-0.7 bohr returned
`observed_met` on both normal and warm-updates-disabled replays, with two solves
each. The native capture facts/decisions were `(audit, success, updates,
retain) = (0, true, true, 1)` then `(0, true, false, 0)`; the retained audit
history stayed at 80 bytes. Energy was `-1.1167143251757694 Eh`, with maximum
force difference `1.2714387320755804e-9 Eh/bohr` against an independent PySCF
RHF/STO-3G solve. The PySCF energy was `-1.116714325062551 Eh`.

Receipts are retained outside the source tree under
`/tmp/gqc-2227-r4-audit-capture/`: `build-final.log`,
`native-policy-tests.log`, `new-policy-pytest.log`, `static-checks.log`, and
`endpoint-exact-source.log`. This is the exact #3230 source plus this uncommitted
slice; final PR restacking remains gated on #3230 merging.

## Consequences

The selected native library must provide the capture query. Python remains the
owner of actual snapshot staging and resource fallback, but no longer combines
the role and update flags to decide whether staging is eligible.

## Revisit when

Revisit if the native precision execution controller gains a typed completion
receipt that can own this policy without changing callback failure semantics.

## References

- #2227 R4 follow-up, stacked on #3230.
- `generativeqc_precision_audit_seed_capture_query_v1`.
