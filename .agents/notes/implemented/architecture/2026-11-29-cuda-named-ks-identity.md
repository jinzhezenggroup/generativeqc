# Decision: resolve CUDA named KS identity through the selected native catalog

Status: implemented
Date: 2026-11-29

## Problem

`Calculator` already asks the installed native named-KS catalog to resolve
catalogued CPU selectors. CUDA selectors skipped that query and reached the
Python selector resolver, even when the selected native library exposed a
backend-qualified identity for the same method. Python, SDK and CLI could
therefore enter a CUDA calculation from different discovery authorities.

## Decision

For native DFT carriers and selectors without a stable carrier, query the
selected library's named-KS catalog using the calculator's requested backend.
When the catalog returns a binding, attach the detached `MethodIR` view only
after checking its identity against the native receipt. A catalog miss keeps
the explicit compiler route for unrepresented methods; query failures and
malformed bindings remain errors.

Do not query the CPU-only v1 grid policy for a CUDA identity. Preserve the
existing CUDA grid defaults and the canonical CUDA r²SCAN-3c correction-budget
gate, including when the catalog describes the graph as basis-bound.

## Invariants

- CPU named-KS resolution is unchanged.
- CUDA discovery does not imply CUDA endpoint admission or execution support.
- Explicit compositions and custom graphs keep their existing validation.
- Grid policy, resource admission, precision, correction arithmetic and
  scientific execution are unchanged.
- The same selected library supplies catalog identity and later contextual
  admission.

## Evidence

- `tests/python/test_named_ks_registry_discovery.py::test_cuda_calculator_resolves_named_identity_from_selected_backend` uses a
  mock native catalog ABI to verify the CUDA backend and selected graph identity
  reach `Calculator`'s KS-resolution boundary without invoking the public Python
  selector resolver. It does not execute a GPU calculation.

## Revisit when

The compiler graph adapter can be removed only after native identity metadata
contains every Python-side model view required by resource planning and public
result metadata.

## References

- #2227, R5 front-end and method-resolution migration.
- `docs/reference/python_execution_contracts.md`
