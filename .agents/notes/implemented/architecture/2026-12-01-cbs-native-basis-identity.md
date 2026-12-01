# Decision: Bind CBS built-in bases to the selected native catalog

Status: implemented
Date: 2026-12-01

## Problem

`CBSBasis` is also a metadata object used without a native runtime, so it
captures the local canonical record at construction. A later
`CCSDTCBSCalculator` can select a different installed library, but the
workflow previously carried the earlier package-derived records directly
into native CBS identity and scheduling.

## Decision

Retain a private copy of an original built-in selector in `CBSBasis` while
keeping its ordinary offline snapshot behavior. When a workflow selects its
policy library, bind built-in orbital records and named correction/auxiliary
records to that same catalog before constructing native CBS identities and
schedules. Require the selected record for a `CBSBasis` selector to preserve
the captured full `BasisSet.identity`; a selected refusal or identity change
is final and never retries portable metadata.

Reject unsupported external `ResourceBudget` input before loading the policy
library or querying the built-in catalog. If an older library has no built-in
catalog, retain the captured portable record; if it has the older name/checksum
catalog but no complete-record query, use its existing checksum-verified
metadata compatibility path. Explicit `BasisSet`, ECP-bearing custom records,
and canonical JSON inputs remain caller-owned and bypass built-in selection.
CBS component execution and composition are unchanged.

## Invariants

- Catalog aliases and representations retain their full canonical identity.
- Native binding uses the same selected library as CBS plan/schedule policy.
- A selected native refusal or changed captured identity does not fall back.
- Offline `CBSBasis` metadata construction does not load the runtime.
- External global-budget refusal precedes native library loading and catalog
  selection.
- Explicit records and JSON retain their existing identity and ECP boundaries.

## Evidence

- `tests/python/test_ccsdt_cbs.py::test_cbs_binds_builtin_records_from_the_selected_catalog`
  disables portable record resolution and checks orbital, correction, and
  auxiliary aliases against the linked complete-record ABI.
- `tests/python/test_ccsdt_cbs.py::test_cbs_selected_basis_refusal_and_identity_change_are_final`
  injects selected refusal and identity drift and confirms neither retries.
- `tests/python/test_ccsdt_cbs.py::test_cbs_explicit_basis_and_json_keep_their_compatibility_path`
  covers custom/JSON inputs and the older catalog metadata path.
- Construction, basis-contract, auxiliary-contract, and budget-refusal checks:
  **26 passed** in
  `/data/jzzeng/gqc-2227-f-cbs-native-identity.20261201-evidence/cbs-construction.log`.
- The same selected product's prior native basis/SDK/CLI and resource-identity
  combination passed **175 tests** with **23 device-only skips**; see the
  `r5-catalog-failure-control` receipts.

## Consequences

Named CBS basis records are tied to the selected library before scheduling,
while `CBSBasis` remains usable as a portable metadata value. This deliberately
retains the initial offline snapshot so catalog identity drift can be detected
instead of silently changing an already captured scientific input.

## Revisit when

Revisit this boundary if `CBSBasis` becomes a lazily resolved selector API or
if the native basis-record DTO changes any identity-bearing fields.

## References

- Native basis-record ABI: `include/generativeqc/builtin_basis_record.h`
- CBS catalog binding: `python/generativeqc/cbs.py`
