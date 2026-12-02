# Decision: Spill screened-direct WASM integral-cache misses to OPFS

Status: implemented
Date: 2026-11-30

## Problem

Compact molecules above the packed ERI budget can spend most of their SCF
time regenerating identical shell quartets that do not fit the RAM cache.
Running the full integral kernel faster is not the same as removing this
repeated geometry-only work. Storage cannot extend the WASM linear heap.

## Decision

Keep the screened stream, FP64 RAM cache and contraction order. On a cold
visit, append a bounded prefix of RAM misses to a job-local OPFS file. Replay
the prefix sequentially with one 1 MiB staging buffer; never publish an
incomplete quartet. The file is capped at 512 MiB, and an exclusive lease,
not a filename or a geometry hash, establishes validity. Unsupported OPFS,
allocation or I/O failure leaves the same screened recomputation path.

The Worker clears the file at completion or at the next acquisition after
an interrupted Worker. A fixed filename bounds any abandoned scratch data.
Do not enable this route for geometry optimizations: geometry changes would
invalidate the integrals. Small packed, post-HF and range-integral owners do
not gain a new spool in this change. No WebGPU, threshold change, lowered
precision or automatic density fitting is involved.

## Verification

`examples/web/eri-scratch-smoke.mjs` exercises missing storage, exclusive
lease, short reads, quota failure, and cleanup. A compiled WASM probe also
checked replay across staging-buffer seams plus injected I/O failures.
Run the compact endpoint with `GQC_WEB_URL` set via
`examples/web/wasm-direct-smoke.mjs`; compare `GQC_WEB_ERI_SCRATCH=off`
against the same engine with scratch enabled. Use a normal temporary profile
to distinguish actual disk backing from private-context OPFS.

Matched Chromium runs with the same WASM on the same host: planar naphthalene,
B3LYP/Cartesian 6-31G(d), grid level 3, energy only, 166 AOs and 219,644 grid
points. The exact FP64 endpoint fell from 323.02 s to 264.13 s, excluding
download, initialization and scratch acquisition. Both arms converged in 16
iterations and 18 Fock builds with the same energy, -385.8875741759652 Eh
(within 2.59e-7 Eh of independent PySCF). The J/K portion fell from 209.36 s
to 149.61 s; XC remained around 92 s.

Shell quartets computed fell from 25,995,221 to 3,553,045; the 22,442,176
avoided computations became disk reads. The run wrote 407,077,552 bytes
and read 6,920,318,384 bytes across 17 warm builds with no I/O failure.
The normal profile's OPFS file was observed on disk; warm reads can benefit
from the OS page cache. Benzene/PBE0/6-31G(d,p) used its packed RAM route,
not OPFS, and took 45.48 s in the new Chromium build. The CPU-only browser
smoke passed. These are not measurements on Windows Edge or iOS Safari.
