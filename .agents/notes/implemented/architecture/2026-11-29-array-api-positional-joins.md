# Decision: Use one positional TensorIR join for concat and stack

Status: implemented
Date: 2026-11-29

## Problem

Issue #2111 names `concat` and `stack` as needed compiler shape operations.
The standard eager backend already supports them. Tracing those NumPy calls
would bypass TensorIR, while existing view operations cannot join separately
materialized values.

## Decision

Capture both operations with a single bounded `concat` primitive. `stack`
inserts singleton axes before the join. The 64-operand cap bounds per-node
metadata and the number of emitted copy loops. The materializing CPU backend copies
each nonempty operand span into its own region, with aggregate copy work equal
to the output element count and no per-element index table. That count is
separate from existing materialization and boundary-copy budgets. JVP joins
tangents and VJP slices the cotangent back into each operand's space; ordinary
AD accumulation handles repeated operands. Boolean joins are not differentiated.

## Rejected alternatives

Padding and summing full-sized operands increases work with operand count,
changes signed-zero semantics, and does not implement Boolean copies. An
elementwise gather map would make graph metadata depend on array size.

## Invariants and evidence

Only generic positional domains are admitted; joining scientific index spaces
would need a separate semantics contract. The reference backend and native CPU
retain their dtype and finite-value gates; other native backends do not gain
admission. `tests/python/test_array_api_concat_stack.py` compares with
`array-api-strict`, checks serialization and real promotion, and qualifies
native typed copies, derivative spans, and fail-closed admission. A direct adjoint
dot test covers reuse and a zero-width segment. The pinned eager suite on the
`7c7aca16ddd6a7580fd4ff92f8d47c38c59799ff` worktree with this compiler-only
change reported 1381 passed / 5 upstream skips (Python 3.11, NumPy 2.1.3) and
1377 passed / 5 upstream skips (Python 3.13, NumPy 2.5.1); no xfails were
configured. This is not evidence for symbolic or CUDA conformance.

## Revisit when

The later [CUDA qualification note](2026-11-29-array-api-cuda-joins-dlpack.md)
records how the native CUDA backend admits these joins without a CPU fallback.
