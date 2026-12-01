# Decision: Qualify native CUDA joins and explicitly stage DLPack inputs

Status: implemented
Date: 2026-11-29

## Decision

Reuse the positional join and its AD rules from the
[TensorIR join decision](2026-11-29-array-api-positional-joins.md). CUDA emits
one kernel per materialized join, using a bounded branch tree over nonempty
input spans. Each logical output reads and writes one element, including
repeated operands, so count both bytes even when operands share an arena offset.
The regular child accessor handles virtual views and nontrivial layouts. No
host-computed index table or fallback is needed.

Allow DLPack ingestion only through an explicit resident-copy operation.
CuPy owns the `copy=False` DLPack import; the native resident stream waits for
an event on the CuPy consumer stream. The native side verifies local device
memory and the destination span before queueing a D2D copy. The imported view
and event outlive the synchronous operation, including failure cleanup. The
resident copy remains valid after the producer changes or dies; inputs still
undergo the resident numerical validation before replay.

## Rejected alternatives

Calling `asarray` or downloading the DLPack input would silently change device.
Borrowing an external pointer through resident replay would instead require a
new replay/stream ownership contract and pinned producer lifetime. Do not call
the explicit D2D path end-to-end zero-copy or infer it enables resident export.

## Evidence

On the worktree based on `7c7aca16ddd6a7580fd4ff92f8d47c38c59799ff`, Slurm job
12400 passed all eight standalone Array API CUDA cases, including FP32, FP64
and mixed-precision joins, repeated replay, and NumPy JVP/VJP/dot comparisons.
Job 12402 passed the CuPy 13.6 DLPack cross-stream input/snapshot gate. After
moving the CuPy adapter into the runtime package, job 12407 passed all nine
combined cases. The jobs used the RTX 5090 with CUDA 12.9.86, `sm_120`, and
Slurm-assigned visibility.
Only input handoff is covered. Ordinary `xp.compile` continues to use host
staging; neither symbolic standard conformance nor a performance speedup is
claimed.
