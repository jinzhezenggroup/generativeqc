# Decision: Require the composed Direct CPU preliminary inventory

Status: implemented
Date: 2026-12-01

## Problem

Direct CPU HF and KS already quote explicit and automatic preliminary guesses
through native inventories. A missing inventory ABI on a selected library
silently switched the frontend back to separate provider estimates. Those
estimates do not carry the composed per-item seed dispositions and serialized
workspace layout used to validate native preparation.

## Decision

For eligible strict FP64 Direct CPU requests, require the composed preliminary
query when a library has been selected. Report an unavailable inventory rather
than changing accounting or defaulting to Hcore. A native topology refusal or
numeric budget skip still means exactly what the native owner publishes.

Do not remove standalone preliminary estimates where there is no composed
owner, including offline estimates and fitted or CUDA contexts. Do not query
preliminary resources to revive a target with no feasible provider.

## Evidence

`tests/python/test_native_preliminary_resources.py` exercises missing explicit
and automatic inventory entry points for both Direct CPU HF and KS, alongside
native refusal, malformed receipts, and installed SDK/CLI quote and execution
checks. The initial-guess policy tests retain independent fallback coverage
for requests without a composed owner.
