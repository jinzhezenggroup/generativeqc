# Decision: Selected KS catalog protocols are required

Status: implemented (pending CI and integration)
Date: 2026-12-02

## Problem and decision

Graph construction previously downgraded missing v3 to an identity-only
lookup and reconstructed a Python MethodIR. Missing grid-policy and plan
symbols likewise changed the default/compiled program owner. CUDA
split-hybrid Hessian and ECP saddle admission could reconstruct an identity
from Python when the selected catalog was absent.

Require the current selected graph, policy, registry and plan protocols.
A successful catalog miss still enables explicit compiler/noncatalog work;
library-free descriptors remain portable. Keep native v1/v2 identity-only
queries as read-only APIs, not as graph-construction alternatives. A linked
Hessian domain authenticates its identity through the shared native lookup,
not a duplicate Python resolver. Missing ABI is a refusal; unsupported
physical capability remains a separately qualified scientific boundary.

## Evidence and invariants

Tests migrate old-ABI success cases to refusal and exercise explicit misses,
library-free descriptors, current graph receipts, native errors, corrupted
identity and correction parity. Existing numerical tests are preserved.
No native numerical code changes; the source build and full CPU CI remain
required. No CUDA execution is claimed.

## References

- #2227 R6.6; #3440
- The selected basis/method ABI retirement note in this PR.
- R5.2 functional projection is independently tracked in #3439.

Agent: ChatGPT
Model: GPT-6.2
