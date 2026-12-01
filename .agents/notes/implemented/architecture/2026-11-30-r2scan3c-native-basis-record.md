# Decision: Transport the Canonical r2SCAN-3c Basis from Its Native Owner

Status: implemented
Date: 2026-11-30

## Problem

Canonical `Calculator` admission for r2SCAN-3c already selected the native named-method
catalog, whose generated fixed-basis template defines the method's orbital basis. Python
nevertheless reopened the package JSON to construct the same basis object. This left normal
admission dependent on package data I/O and split ownership of one fixed method basis.

## Decision

Extend the existing fixed-basis catalog generator to embed the exact source JSON bytes as an
immutable native string alongside the already-generated basis template. Export one
method-specific `generativeqc_r2scan3c_basis_record_v1` query from
`<generativeqc/method_catalog.h>`. Keeping the declaration out of the umbrella header avoids
invalidating unrelated compiled kernels when editing catalog metadata APIs. The query returns
the DTO only while
the canonical RKS method entry still points at the generated template and its name and basis
identity match that template.

When canonical `Calculator` setup has a selected native library, Python requests that record
and passes its bytes through the ordinary bounded canonical JSON/checksum validator and basis
deserializer. Missing protocol support or native refusal is an error; this selected native
path never retries package JSON. The loader without a library remains an explicit offline
snapshot path for references and caller-owned workflows.

## Invariants

- The qualification remains limited to canonical r2SCAN-3c's fixed def2-mTZVPP H-Ar basis in
  spherical representation; it does not widen elements, basis forms, or methods.
- The generated template and full DTO originate from the same checked source record. Basis
  identity, provenance, and canonical decimal values remain unchanged.
- Generic basis-pack contents and checksums are not modified.
- Explicit caller-supplied basis workflows retain their existing validation and do not use
  this method-specific query.
- The returned pointer is immutable library-owned storage, valid until unload; the query
  performs no runtime file access, Python import, device probe, provider initialization, or
  numerical work.

## Rejected alternatives

- Extending the generic basis catalog or basis-pack checksum would widen ownership beyond this
  one method and create unrelated compatibility surface.
- Returning only the native FP64 template arrays would discard the canonical DTO's exact
  decimal strings and provenance needed by Python's existing basis identity validation.
- Falling back to JSON after a selected native library rejects its fixed basis could hide a
  catalog/package mismatch, so the native admission path fails closed.

## Evidence

- `tests/python/test_cli_method_catalog_codegen.py` verifies deterministic generated catalog
  output; initial clean-tree run passed 5 tests and 12 subtests.
- Native ABI byte identity, H-Ar/spherical identity, fail-closed behavior, and Calculator
  no-file-read coverage are exercised by `tests/python/test_r2scan3c_public_api.py`.
- CPU build and focused native test receipts are retained with the isolated worktree under
  `evidence/r2scan3c-native-basis/`.

## Consequences

The compiled library carries one additional immutable canonical JSON string for the method.
The Python package JSON remains present for offline use and independent references, but normal
canonical Calculator admission no longer reads it after selecting the native method owner.

## Revisit when

Revisit if the method's canonical basis owner or source representation changes, if other
fixed-basis methods require the same transport, or if the full canonical DTO can be exposed
through a stable generic record ABI without broadening admission semantics.

## References

- Issue #2227, R5 native built-in catalog migration.
- Base source: `9a704e3f33f9c9207a35d70e5131a0b725dc8f18`.
