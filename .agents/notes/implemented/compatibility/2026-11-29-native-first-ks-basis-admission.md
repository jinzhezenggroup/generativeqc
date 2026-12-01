# Decision: Native-First KS Basis Admission

Status: implemented
Date: 2026-11-29

## Problem

KS resource admission snapshotted a named basis through Python before passing
the selected native library to basis topology queries. That converted aliases
and catalog misses to Python-owned metadata first, so a linked catalog could
not authoritatively resolve the original selector.

## Decision

When KS resource admission receives a library advertising the built-in basis
catalog, resolve a named selector through the native catalog before creating
the portable `BasisSet` metadata record. The adapter verifies the canonical
name and complete source-pack checksum before the Python record is used to
preserve raw basis fields, ECP metadata, and provenance in the KS request.
Native refusal, partial protocol, or catalog mismatch is final.

Offline planning with no selected catalog keeps the metadata path. Explicit
`BasisSet` records, local JSON inputs, and shell sequences remain caller-owned
and never become built-in selectors. Calculator prepared execution continues to
create recognized built-in systems through the existing native catalog API;
this change does not claim that all Python setup or method resolution is
compiler-free.

## Invariants

- A linked catalog is authoritative once any catalog symbol is advertised.
- Canonical name and source-pack checksum must match before package metadata
  describes a native-selected built-in basis.
- A native miss, incomplete catalog ABI, or identity mismatch never retries
  the Python alias table.
- Explicit/custom and offline/legacy paths retain their existing owners.

## Evidence

- `tests/python/test_native_basis_builtin.py` covers KS alias parity, final
  catalog rejection, explicit-record preservation, and prepared PBE parity
  between native built-in creation and the explicit-record route.
- `tests/native/test_basis_catalog_sdk.cpp` and
  `tests/python/test_native_basis_catalog.py` independently verify SDK catalog
  provenance and installed runtime behavior.
- `tests/native/test_cli_runtime.py` verifies CLI alias topology identity with
  an empty interpreter path.

## Revisit when

The native catalog publishes an owned complete resource-shape descriptor, or
KS resource metadata no longer needs the matching portable record bridge.
