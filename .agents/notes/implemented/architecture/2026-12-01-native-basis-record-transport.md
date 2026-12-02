# Decision: Transport complete built-in basis records from the native catalog

Status: implemented
Date: 2026-12-01

## Problem

The linked basis catalog's expansion tables retain numeric FP64 values but not
the original decimal text or all identity-bearing `BasisSet` fields. Rebuilding
a Python basis record from those tables would therefore risk changing exact
identity and provenance. Reading the package JSON at runtime would leave the
native catalog unable to serve as the source of truth for built-in selection.

## Decision

Extend the existing catalog generator to emit Cartesian and spherical canonical
record JSON beside each numerical `BasisRow`, using the same bundled basis-pack
input. The versioned `generativeqc_builtin_basis_record_query_v1` C ABI resolves
the existing selector to its canonical name and borrows the selected immutable
record JSON and source-pack SHA-256 from loaded-library storage.
The opt-in SDK header isolates the metadata ABI from the core execution and
generated CUDA translation units that only include the main header.

The current bundled built-in pack is ECP-free. Its records explicitly carry
`ecp_core_electrons: 0` and `ecp_data: null`; generation rejects shell or basis
metadata that the DTO cannot preserve. Adding an ECP-bearing catalog record
requires extending the generator and native representation to transport its
complete ECP identity before that record can be admitted.

The selected-library Python facade detaches the JSON receipt into an immutable,
checksum-validated `BasisSet` and checks its full identity before native
expansion. An older catalog with no record query keeps the previous portable
metadata check against its pack checksum. This absence case is separate from
a failed advertised query, which remains authoritative.

This ABI is only for selectors in the built-in catalog. Unknown names, custom
records, and unsupported representations fail closed. Existing explicit/custom
JSON workflows remain separate and unchanged; this query is not a fallback for
them.

## Rejected alternatives

- Reconstructing canonical records from native floating-point expansion tables
  loses original decimal spelling and can alter the `BasisSet` checksum.
- Reading the package JSON during a native query adds runtime file/package
  dependence instead of using the linked catalog's immutable source.
- Treating custom or ECP-bearing records as built-ins would widen the catalog
  contract without authoritative native identity data.

## Invariants

- Names are resolved by the same native catalog as basis expansion; aliases
  return byte-identical canonical records.
- Cartesian and spherical records retain distinct representation-bearing
  checksums.
- The record checksum and source-pack checksum remain separate identities.
- Returned pointers are borrowed immutable library storage; callers do not free
  them and must not outlive the loaded library.
- Refusal does not publish partial output, and does not trigger a Python, file,
  compiler, provider, or device fallback.
- Explicit/custom JSON compatibility remains owned by its existing path.

## Evidence

- `tests/python/test_cli_basis_record_generator.py` compares every catalog
  record in both representations against Python's canonical `BasisSet` identity
  and verifies generation refuses unrepresented ECP metadata.
- `tests/native/test_builtin_basis_sdk.cpp` checks alias equivalence,
  representation identity, ECP-free fields, source-pack provenance, and
  fail-closed invalid/custom selectors and representations.
- `tests/python/test_native_basis_catalog.py` disables the portable pack and
  compares named and explicit basis energy/force replay across cold, warm,
  moved, and moved-warm execution.

## Consequences

The generated header contains full record strings in addition to numerical
expansion tables, increasing the linked catalog's read-only data. The focused
CPU build and SDK test remain the acceptance gate for the ABI implementation.

## Revisit when

Revisit the DTO schema before adding ECP-bearing built-ins or any catalog
metadata that is not represented losslessly. Native-free data workflows and
explicit/custom JSON retain their separate paths.

## References

- `include/generativeqc/builtin_basis_record.h`
- `tools/generate_cli_basis_pack.py`
- `src/molecule/basis_catalog.cpp`

## Superseding decision

The selected-runtime absence fallback is retired by
[the R6.6 current-protocol decision](../compatibility/2026-12-02-retire-selected-basis-and-method-abi-fallbacks.md).
