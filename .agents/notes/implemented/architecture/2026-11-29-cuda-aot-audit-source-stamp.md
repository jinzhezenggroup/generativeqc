# Decision: Keep the CUDA AOT audit stable across unrelated source edits

Status: implemented
Date: 2026-11-29

## Problem

Independent runtime cutovers conflicted on one generated JSON line even when
they changed neither AOT capabilities nor the status of retained evidence. The
top-level current-source stamp forced serialization in the merge queue.

## Decision

Recompute the native source digest in the checker and pass it to retained
compile, endpoint, card comparison, and default-promotion checks. Keep original
source identities and source-match decisions in the rendered evidence. Do not
also write the current digest to the checked-in capability report.

## Invariants

Static changes still require a regenerated audit. Source-match transitions
still change the report, and promotion still requires source-matched evidence.
Historical receipts retain their original source, binary and device identities;
the generated capability report is not a current qualification receipt.

## Evidence

The report is identical for two distinct current identities that leave all the
retained evidence historical. Existing compile, endpoint and promotion gates
still exercise matched and mismatched source identities.

## References

- [CUDA AOT capability checks](../../../../docs/maintainer/performance_engineering.md#cuda-aot-capability-and-global-default-decisions)
- [#2227](https://github.com/jinzhezenggroup/generativeqc/issues/2227)
