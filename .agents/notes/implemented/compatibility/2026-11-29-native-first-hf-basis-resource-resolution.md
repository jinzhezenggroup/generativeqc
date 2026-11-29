# Decision: Native-First HF Resource Basis Selection

Status: implemented
Date: 2026-11-29

## Problem

HF resource planning converted built-in basis names into package records before
using an explicitly supplied native library. That left Python as the alias
authority even when the selected library exposed the installed basis catalog.

## Decision

When an HF resource request receives a library advertising any built-in basis
catalog symbol, resolve named selectors through the native resolver first and
verify the returned name and pack checksum against the portable metadata used
for resource shape. A selected catalog rejection, incomplete protocol, or
identity mismatch is final. If no catalog symbol is available (or no library
was supplied), retain the portable metadata route for older adapters and
offline estimates.

Caller-owned `BasisSet` records, local JSON files, and explicit shell inputs
remain on their existing paths. This decision does not change KS method
resolution, Calculator force dispatch, or compiler-owned method graphs.

## Invariants

- A native catalog is authoritative once any of its selection/materialization
  symbols are advertised; native refusal never retries through Python aliases.
- Native canonical names and source-pack checksums must match the installed
  package metadata before that metadata can describe resource topology.
- A library with no basis catalog preserves the prior portable estimate path.
- Explicit caller records are never replaced by a same-name catalog record.

## Evidence

- `tests/python/test_native_basis_builtin.py` exercises native-first HF alias
  selection, catalog refusal, explicit-record preservation, and catalog/Python
  identity parity.
- `tests/native/test_cli_runtime.py` compares CLI topology identities for
  `STO_3G` and `sto-3g` while running the CLI with no interpreter on `PATH`.
- `tests/python/test_native_basis_catalog.py::test_public_sdk_runtime_without_interpreter_compiler_or_data`
  runs the installed C++ SDK endpoint with empty `PATH` and `PYTHONPATH`.

## Revisit when

The portable resource-estimation APIs become intentionally native-required, or
the catalog ABI gains an owned resource-shape descriptor that removes the
remaining Python metadata bridge.
