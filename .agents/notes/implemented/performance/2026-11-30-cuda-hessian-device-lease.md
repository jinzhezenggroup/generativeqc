# Decision: Bound wide CUDA Hessians by the caller's device lease

Status: implemented
Date: 2026-11-30

## Problem

The dense Python CUDA frontend clipped the caller's explicit wide-response
lease at 20 GiB. On a 64-atom, 256-AO, 1216-auxiliary r²SCAN RKS fixture,
the endpoint prepared successfully but that clip left only 230,633,984 bytes
before repeated-RHS planning. The 411,041,792-byte CPKS operator did not fit,
and the 1,081,344 one-electron jobs had no admitted parallel batch. A Slurm
probe spent its four-minute limit in frozen-source preparation.

## Decision

Resolve the explicit dense lease in the shared Python Hessian planner, without
the fixed clip. Keep the default 2 GiB endpoint limit unless the dense caller
requests the wide grid/integral allowances and supplies an explicit applicable
device budget. Before authorizing the response, subtract the overlapping SCF
peak from both effective caps that apply; the native device ledger separately
enforces live allocations and outstanding promises. HVPs and ordinary dense
calls retain their existing limit, and native work/byte gates are unchanged.

## Evidence

With the same RTX 5090 fixture and explicit 29 GiB aggregate budget (1 GiB
reserved), the planner granted about 21.79 GiB after overlapping reservations.
The native endpoint retained the 411,041,792-byte operator and scheduled all
1,081,344 one-electron jobs in the parallel path. It reached the first column,
which hit a separate native execution error in the local stacked build; this
is admission evidence, not a complete-Hessian timing or numerical pass.
The existing front-end resource-plan test covers a tighter per-device cap
above 20 GiB and subtracts the SCF peak without adding a test or GPU CI job.
