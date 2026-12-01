# Decision: resolve built-in Libxc aliases from the native registry first

Status: implemented
Date: 2026-11-29

## Problem

The public `libxc:` spellings overlap two domains: aliases for packaged named
KS programs and selectors for automatic Libxc recipes. Python consulted its
compiler method-name index before the selected native artifact's catalog to
decide which path owned an alias.

## Decision

When a selected native library is available, ask its backend-neutral named KS
registry whether the normalized selector is a packaged alias before consulting
the compiler's built-in-name index. A registry hit goes to the existing named
catalog constructor path. A miss retains the existing compiler classification
for dynamic Libxc registrations and known-but-unsupported built-in graphs.
Direct parser calls without a selected library keep their existing pure-Python
behavior; libraries without the optional registry symbol retain compatibility.

## Invariants

- A selected registry error is final, not a reason to retry compiler discovery.
- Native lookup only selects public named programs; it does not broaden backend,
  basis, property, or contextual admission.
- Dynamic Libxc registrations and unsupported composite/method failures keep
  their previous compiler-owned semantics.

## Evidence

The named-registry integration tests cover native alias hits with compiler
automatic discovery disabled, dynamic-selector catalog misses, and the existing
unsupported composite boundary.

## Revisit when

The native catalog no longer contains the same public alias projection or the
automatic Libxc selector namespace becomes unambiguous.

## References

`tests/python/test_named_ks_registry_discovery.py`; `docs/reference/python_execution_contracts.md`.
