# Decision: Carry exact named KS graph construction data in the native lookup

Status: implemented
Date: 2026-11-30

## Problem

The Python constructor asked the selected library to bind a built-in KS selector
but still resolved the returned manifest name again to obtain its `MethodIR`.
Warm graph memoization does not remove that duplicate work on a cold constructor.

## Decision

The native catalog generator emits a compact, versioned graph construction record
next to the native execution projection. Lookup v3 returns that record only on
a backend-admitted catalog hit and borrows it from immutable library storage.
Python reconstructs existing compiler types and verifies both the semantic and
manifest identities. This is not a generic serializer or a new mathematical IR.
Existing `MethodIR` invariants, including sealed r²SCAN-3c composition, still apply.

The identity-only lookup stays on v2/v1; it neither copies the record nor loads
the codec. Only the absence of v3 permits v2/v1 graph reconstruction by name.
An advertised v3 reporting malformed data or a mismatched graph is an error,
not a request to retry discovery. A successful miss is distinct from such errors;
the surrounding caller still owns custom and dynamically available methods.
The constructor's exact B3LYP, WB97M-V, and PBE0 capability comparisons also
use identity-only lookup. This does not migrate all downstream scientific
admission: curated lowerer checks, coefficient-variable Hessian profiles, and
the reduced r²SCAN-3c electronic carrier can still use Python compiler recipes.

## Rejected alternatives

- Recovering exact graph coefficients from native doubles loses rational identity.
- Embedding `MethodIR.to_payload()` repeats derived provenance and is not a
  constructor format. The generator carries inputs and both digest expectations.
- Moving this into the v2 receipt would force graph work on identity-only callers
  and break existing library compatibility.

## Evidence

`test_cli_method_catalog_codegen.py` round-trips every backend-admitted row,
including both spins, aliases, and every primitive family. Native catalog tests
forbid cold named re-resolution and exercise an intentionally corrupted receipt,
the old ABI, and identity-only behavior independently.

## Reference

Issue #2227 (R5 named-method construction ownership).
