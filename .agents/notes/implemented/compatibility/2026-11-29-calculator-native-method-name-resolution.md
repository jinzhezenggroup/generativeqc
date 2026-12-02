# Decision: resolve canonical Calculator methods from the selected native registry

Status: implemented
Date: 2026-11-29

## Problem

`Calculator` used the packaged Python method-name map to classify even exact
canonical ABI method names before the selected runtime's existing named-method
registry could resolve them. This left a Python-owned production precheck in a
path already backed by a native method catalog.

## Decision

For string-based `Calculator` construction, query the selected library's
`generativeqc_method_from_name` registry before consulting the Python map. A
successful ID must match the packaged ABI identity. A present registry that
rejects a packaged canonical name or returns inconsistent identity fails
closed. Missing registry symbols, Python-only aliases, non-ASCII names, and
compiler-only compositions retain their prior fallback paths. An absent
name-lookup symbol leaves the prior ID routing intact, although the existing
selected-capabilities query still enforces its own registry requirement.
`MethodIR` inputs and public `method_capabilities()` behavior are outside this
cutover.

## Invariants

- Registry lookup is performed against the same device-selected library later
  used by the `Calculator`.
- Native errors and canonical-name rejection are not retried through the Python
  resolver.
- Python aliases and explicit compiler compositions remain supported.
- The packaged manifest remains an ABI consistency check, not the canonical
  name lookup owner.

## Evidence

Focused tests assert the native canonical hit, alias miss, fail-closed rejection,
and successful `Calculator(method="rhf")` construction with both the Python
name map and compiler method resolver disabled.

## Revisit when

The native method-name registry changes its canonical-name contract or the
Python manifest ceases to be the compatible ABI identity projection.

## References

`tests/python/test_selected_native_method_capabilities.py`;
`python/generativeqc/_method_native.py`.

## Superseding decision

The selected-runtime absence fallback is retired by
[the R6.6 current-protocol decision](../compatibility/2026-12-02-retire-selected-basis-and-method-abi-fallbacks.md).
