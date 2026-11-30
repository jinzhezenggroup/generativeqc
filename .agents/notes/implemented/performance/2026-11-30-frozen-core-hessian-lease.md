# Decision: size the wide Hessian one-electron cache from its lease

Status: implemented
Date: 2026-11-30

## Problem and decision

The dense wide-grid Hessian imposed a fixed 256-MiB ceiling on the cache of
Cartesian core/overlap derivatives and weighted one-electron columns. A
96-atom, 256-AO shape needs 302,653,440 bytes. The independently checked device
lease can fit this cache even when the hard ceiling refuses it. The wide path
also ignored an explicit `max_frozen_core_bytes=0`.

Use the checked panel size and remaining device lease on the wide path.
Keep the existing admission priority up to 256 MiB, but use the threshold
only for ordering: larger panels can use spare capacity after the caches
that previously had access to that capacity. Distinguish an unset override
from an explicit limit, including zero. Keep the ordinary targets,
allocation-refusal replay, separate work and sizing checks, and standalone
HVP behavior. This does not change the derivative maps or the C ABI.

## Evidence

The existing host mandatory-ownership test passed. A manual variant of the
same compiled owner and allocation double exercised 288 directions and 256 AO:
zero and explicit/aggregate allowances one byte short retained no cache;
exactly sufficient explicit and aggregate allowances retained 302,653,440
bytes and released them when the owner was destroyed. No CI case was added.

The same prepared shape on RTX 5090 (Slurm job 12617, 32 water molecules,
82,944 grid points, Cartesian r²SCAN/DF) retained 302,653,440 bytes in the
candidate and none with the old limit. The matched incremental builds were
stopped after preparation for this control; it is not a complete Hessian
benchmark or a speedup claim.
