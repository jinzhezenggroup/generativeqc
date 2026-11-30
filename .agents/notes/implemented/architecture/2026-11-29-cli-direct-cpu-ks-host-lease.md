# Decision: Lease host resources for ordinary CLI Direct CPU KS

Status: implemented
Date: 2026-11-29

## Problem

`run --host-bytes` could quote the ordinary all-electron Direct CPU LDA/PBE
RKS/UKS inventory while execution proceeded through an unleased calculation.
The CLI needed to bind this exact budget to the native KS resource owner.

## Decision

For the qualified FP64 CPU LDA/PBE graph, the CLI prepares and executes one item
through the public named-KS batch API with a `HostResources` pool sized to the
effective host limit. The request includes the selected grid and energy/force
properties. JSON identifies this enforcement with
`resource_admission.owner=native-direct-cpu-ks-host-lease-v1`. The command does
not retry through an unleased owner.

## Invariants

- Qualification is tied to the exact LDA/PBE program and excludes density
  fitting, packed ERIs, ECPs, initial guesses and corrected/nonlocal graphs.
- The plan and execution use the same method, grid and requested properties.
  The native reservation must match the dry-run peak before execution.
- Other accepted host-budget paths retain their documented estimate or
  endpoint-specific admission behavior; the lease does not imply an RSS bound.

## Evidence

`tests/native/test_cli_runtime.py` checks default and explicit-grid energy/force
plans, exact and one-byte-short limits, lease attribution and parity with the
unbudgeted ordinary endpoint.

## References

- #2227, #3235
- [Native CLI host admission](../../../../docs/user/native_cli.md)
