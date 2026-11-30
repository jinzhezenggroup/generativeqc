# Decision: Keep diagnostic CUDA events out of nested capture

Status: implemented
Date: 2026-11-30

## Problem

The 256-AO fitted Hessian reached its first column with component tracing
off but failed at the column's CUDA submission with tracing on. The column
trace begins on a normal stream; its CPKS physical operator is also called
while GMRES constructs a conditional graph. Treating those nested scopes as
ordinary stream work inserted event records into the conditional body. At
scope teardown the failed timing requests surfaced as a CUDA error at the
next submission, despite a successful response computation.

## Decision

Observe stream capture on entry to enabled nested trace regions, rather than
assuming the top-level operation's mode never changes. Captured scopes retain
their host and logical evidence but do not allocate, record, or synchronize
CUDA events. The enclosing stream remains timed. The evidence reader checks
the explicit capture marker and event count and leaves replay on the nearest
timed ancestor instead of assigning it a fabricated per-component duration.

## Invariants

Disabled tracing does not query CUDA or introduce a fence. A real timing
failure outside capture still invalidates the evidence. The change does not
clear CUDA's last error, suppress a scientific failure, or change the solver's
graph, checks, or work limits. Existing mock and parser cases exercise this
behavior without adding default-CI cases or a GPU job.
