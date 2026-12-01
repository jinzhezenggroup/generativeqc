# Decision: Native paired ownership for progressive HF

Status: implemented

Date: 2026-12-01

## Problem

The progressive HF scheduler already owns stage ordering, while Python creates
and closes the source and target `PreparedBatch` objects. Their native batch and
context handles form a borrowed pair: each batch must be destroyed before its
context. Keeping this cleanup in Python leaves a real prepared-owner lifecycle
in the Python controller.

## Decision

Add a synchronous v2 callback result that explicitly offers a prepared batch
and context to the native progressive scheduler. Both ABI versions use one
event schedule; v2 adds handle transfer and native cleanup. The scheduler adopts
only offered handles and destroys target before source, batch before context.
Python remains responsible for stage operations and closes each wrapper before
native destruction; the wrapper clears its borrowed handle fields without
calling the native destroy functions.

Offer handles only for isolated, one-item CPU RHF/UHF batches with no density
fitting, auxiliary basis, initial guess, resource plan or lease,
profiling, derivative/resource plan, or live Python sidecar. The prepared owner
and scheduler must resolve to the same native image and report the same source
identity. Other cases remain on the existing Python cleanup path. No context or
workspace is retained between stages or after the synchronous call.

## Invariants

- The v2 callback is synchronous; the Python owner and callback state stay live
  until the native call returns.
- A transferred batch borrows its paired context, so batch destruction always
  precedes context destruction.
- Target ownership is released before source ownership; duplicate contexts are
  destroyed only after both batches close.
- Transfer occurs only after Python preparation succeeds. Native cleanup still
  runs when a later callback fails, and the original Python exception is
  re-raised after the native call completes.
- The library/image and source-identity check ensures the scheduler's destroy
  symbols own the transferred handles. Unverified library identity or sidecar
  state prevents transfer.
- Do not retain an idle native context between source and target or across
  audits; such retention would need explicit allocation accounting and a
  separate lifetime proof.

## Evidence

`tests/native/test_progressive_hf.cpp` compares v1/v2 receipts and exercises
reverse cleanup on success, prepare and execution failure, and shared-context
exactly-once destruction. Python tests cover v2 callback transfer, native-image
and source-identity checks, sidecar fallback, and wrapper invalidation. The
linked CPU RHF/UHF endpoint in `tests/python/test_progressive_controller_native.py`
compares forces and energy against PySCF and checks paired, one-owner, and
default RHF Hückel no-transfer routes.

## Revisit when

Broaden eligibility only after linked endpoint tests demonstrate the same
destructor-library, sidecar, and resource-lifetime invariants for the additional
backend or prepared-owner type.
