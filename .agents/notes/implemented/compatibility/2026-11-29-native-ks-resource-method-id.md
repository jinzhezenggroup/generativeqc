# Decision: Native KS Resource Method Identity

Status: implemented
Date: 2026-11-29

## Problem

CUDA KS resource descriptors derive a stable carrier from an already-resolved
model, then select its ABI method ID from the Python method-name table even
when the caller had supplied a native library. That left one resource-admission
path with a separate identity owner from native method discovery.

## Decision

When a selected library exposes `generativeqc_method_from_name`, resource
descriptor construction resolves the canonical carrier through that library,
then checks the result against the packaged ABI identity. A native rejection,
query error, or ID mismatch is final. Library-free planning and older libraries
without this registry symbol retain the packaged mapping.

This changes descriptor identity selection only. It does not resolve method
graphs, prepare a calculation, or execute CUDA work.

## Invariants

- A selected native method registry owns carrier identity when available.
- A rejected or inconsistent native identity never retries the Python map.
- A library without the registry and library-free descriptor construction
  preserve the existing compatibility path.
- KS composition, basis/ECP provenance, scientific admission, and execution
  dispatch remain unchanged.

## Evidence

- `tests/python/test_native_ks_resource_method_id.py` verifies native selected
  identity, final native rejection, mismatch rejection, and legacy fallback.
- `tests/python/test_application_precision_transport.py` keeps the library-free
  descriptor/parser contract covered.
- The focused tests passed against the CPU library at `/data/jzzeng/gqc-2227-r4-property-route.1430613c/build-r4-exact/libgenerativeqc.so.0.1.0`;
  this work performed no GPU execution.

## Revisit when

The method catalog publishes an owned resource descriptor that makes this
Python ABI bridge unnecessary, or support for libraries without the registry
symbol is intentionally retired.

## Superseding decision

The selected-runtime absence fallback is retired by
[the R6.6 current-protocol decision](../compatibility/2026-12-02-retire-selected-basis-and-method-abi-fallbacks.md).
