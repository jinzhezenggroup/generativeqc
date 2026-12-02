# Decision: Share the native shell ERI cache owner with the WASM workbench

Status: implemented
Date: 2026-12-01

The browser's automatic dense/packed/shell-direct policy and the native
explicit shell cache both use `CoulombShellStream`. Keep one Schwarz domain,
FP64 orbit order, recurrence, contraction and cost-ranked retention plan.
An explicit packed or shell request takes precedence over the automatic
browser memory policy, so preparation never constructs both sources.

The browser-only extensions compact exact positive zeros in RAM and may
spill uncached blocks to job-local OPFS scratch; a missing or failed spill
still recomputes the same quartets. Cache admission checks the dense extent
before reading or writing each block, so cold and warm traversal agree even
when preceding blocks are compressed. The native path retains dense FP64
cache blocks as before. Neither cache changes the screening threshold or
reduction order.

This supersedes the storage description in the
[WASM shell-direct note](2026-11-30-wasm-shell-direct-coulomb.md) where it
differs. See the [native decision](2026-11-30-cpu-shell-eri-cache.md) and
the [browser spill decision](2026-11-30-wasm-opfs-eri-scratch.md) for
endpoint evidence and limits of the underlying policies.
