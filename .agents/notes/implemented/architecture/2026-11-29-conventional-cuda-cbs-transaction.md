# Decision: Use the native transaction for conventional CUDA CBS

Status: implemented
Date: 2026-11-29

## Problem

The conventional CUDA Python facade invoked each same-reference CBS group
separately even though the native CBS executor already accepts CUDA system and
method descriptors. It also retained a second group-result assembly path.

## Decision

Use the same native transaction and receipt adapter as conventional CPU CBS.
The selected context comes from the requested backend and device. A CUDA
component receipt must name CUDA; a failed native transaction cannot retry
via Python-orchestrated groups. The transaction runs only the requested
energy or energy-plus-force product.

## Invariants

This cutover does not change component convergence, correlation memory caps,
or physical operators. A global `ResourceBudget` still selects the explicit
compatibility path; the facade does not yet transport its device lease to this
transaction. CUDA fitted CBS still uses its existing group path, preserving
its preconvergence and precision receipt semantics until separately migrated.

## Evidence

`tests/python/test_cbs_open_shell_native.py` compares the conventional CUDA
native transaction energies with independent PySCF components. The complete
public CUDA force test covers restricted, unequal-spin and empty-beta paths
against the existing CPU endpoint and rejects the legacy group entry point.

## References

#2227, #3226, #3241
