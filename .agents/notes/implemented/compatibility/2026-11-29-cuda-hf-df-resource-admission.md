# Decision: use the DF capacity envelope for budgeted CUDA RHF admission

Status: implemented
Date: 2026-11-29

## Problem

CUDA HF DF resource planning had three independent size gates. The CLI refused
more than 128 auxiliary AOs and queried the small, Direct-HF provider, which
refused fitted topologies it did not account for. The shared DF planner and
Python decoder also treated the dimensions of a qualified 96-atom workload
(768 orbital and 768 auxiliary AOs) as upper limits on budgeted RHF.

## Decision

Use the existing DF-specific shape inventory from both frontends and size
explicitly budgeted RHF from its source indexing and byte capacities. Keep the
small resident/unbudgeted and UHF domains, separate force budgets, detached
retry reservation, and checked byte arithmetic. Removing a shape ceiling does
not make it safe to reuse the planner for an unsupported spin or provider.
The inventory runs on the host; a feasible allocation quote does not establish
GPU availability or numerical convergence. Execution still validates the
actual basis, memory, and provider.

## Evidence

The native, CLI and Python tests exercise both dimensions above 768 AOs. The CLI
tests check the exact device budget and one byte below it; native tests check
that oversized combined Cartesian indices, large UHF, and large unbudgeted RHF
remain refused. The change affects admission, not the DF integral kernels or
precision, and implies no speedup for previously admitted workloads.
