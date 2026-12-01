# Decision: Run fitted CUDA CBS in the native transaction

Status: implemented
Date: 2026-11-29

## Problem

CUDA fitting modes already use native same-reference scientific owners, but the
Python CBS facade orchestrated sequential fitted groups. The restricted fitted
path also transports a potential FP32 CCSD/Lambda warmup and must preserve
actual native arithmetic diagnostics when ownership changes.

## Decision

Use the native transaction for CUDA fitted CBS with conventional or fitted HF
references, including unrestricted correction groups. Transport the existing
restricted preconvergence controls in the prepared method descriptor. Read
the copied CC/Lambda performance receipt after the native groups have closed.
Interpret requests and executed arithmetic through one receipt adapter shared
with the external-budget compatibility path.

## Invariants

Missing required warmup telemetry still rejects publication. Selecting mixed
or automatic warmup is not proof of FP32 work; native execution flags and GEMM
counters are required. An energy-only request does not request Lambda.
The external `ResourceBudget` path remains separate until the facade can bind
its complete resource contract to the native transaction. This change does not
introduce a new fitted operator or alter CPU fitted admission.

## Evidence

The fitted CUDA tests exercise conventional and fitted HF references,
independent PySCF open-shell composite energies and directional derivatives,
and restricted automatic/forced mixed/FP64 warmup receipts. They reject
Python per-group dispatch after the reference result is obtained.

## References

#2227, #3241, #3242
