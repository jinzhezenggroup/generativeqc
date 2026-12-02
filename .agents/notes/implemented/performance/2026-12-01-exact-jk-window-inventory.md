# Decision: Build exact J/K window metadata in source order

Status: implemented
Date: 2026-12-01

## Problem

The wide unscreened B3LYP/6-31G* spherical Hessian retries on HORM 946
and 24151 had device-idle host gaps on H100 at `74545034a`. The trace for
946 attributed 2855 ms to window inventory and 409 ms to bind. The
ordinary attempt refused from a triangular source count. The certified
attempt returned before inventory because the d-shell case had no
certificate. The wide attempt was the only expensive census.

## Decision

Enumerate distinct symmetry orbit members directly and use stable counting
passes to produce the same ordered shell tuples. Use a comparison sort when
a sparse window has fewer tuples than the shell-index domain. Carry the
canonical source ordinal through sorting, bind its resident offset when its
first row is visited, and count shared work in that pass. When only streaming
can fit, delay materializing a large ordered fallback until it is selected.
Keep the original ordered checks and their refusal precedence.

Count and prefix-sum the per-tile batches before filling them. Bucket
reduction incidences by shell pair and atom, then expand each AO owner
directly into its final contiguous CSR span in group and incidence order.
Compute the optional frozen owner extent from complete orbit multiplicities.
Use the planner's device-ready group descriptors directly for upload and
pre-size the smaller bind buffers.

The host complexity for a dense window with O ordered rows, B raw batches,
E reduction entries, and P output owners changes from
`O(O log O + B + E + P)` to `O(O + B + E + P)`. The old comparison sort
and canonical prefix searches supplied the logarithmic term. The two-pass
radix uses a shell-pair histogram only when bounded by O. Large sparse
windows use a shell histogram or the comparison-sort fallback. Recursive
capacity splitting still counts each attempted tile. Batch and CSR building
were already linear and now avoid growing nested vectors and duplicate
materialization. Bind packing changes from `O(O + B + T)` to `O(B + T)`
for T tiles, before CUDA checks and uploads.

## Invariants

Preserve the canonical partition, recursive split order, anchor and active
atoms, compiler registry/tile order, derivative slot permutations, batch
offsets, reduction summation order, arena bytes, work limits, and reported
refusals. Failed ordinary admission does not yield a reusable window
inventory. An omission certificate changes the source set. Leases can
change tile partitions. The existing AOT selector index is safe to share
and the three attempts retain their own admission checks.

## Alternatives considered

The CUDA resource ledger restricts a prepared device owner to one host
worker. Host workers would also need a new accounting contract for concurrent
early refusals and scratch. A GPU producer could reduce the volume of group
descriptors written on the host, but would require a device staging and
lifetime change and device timing. This change keeps the GPU consumer and
launch sequence.

## Evidence and reproduction

Run `python3 tools/exact_jk_window_inventory.py --baseline 079cca768` with the
repository's Python, a C++20 compiler, and a compiler cache. This opt-in
probe compiles the checkout's host planner and bind packer alongside the
source extracted from `079cca768` (same J/K translation unit as
`74545034a`). The old planner exists only in the temporary build. The probe
compares admission details and metadata element by element across
Cartesian s/p, spherical d, shared centers, certified
sources, retained/streamed windows, the production 2^22 caps, and exact
and one-short limits. Its CUDA stubs are type declarations; no kernels run.
On macOS the harness normalizes the LP64 unsigned counter parameter type
for the extracted source.

The permanent host coverage runs with
`python -m pytest tests/python/test_exact_jk_window_inventory.py`.

Add `--benchmark 3` to alternate fresh before/after processes for
336610 canonical sources. Use
`--horm-shape 24151` for the 50-shell, 90-AO size class (813450 sources).
These runs measure the host inventory and descriptor packing only. In
three fresh pairs on the development host, the median combined times were
979 ms to 284 ms for 336610 sources and 2241 ms to 660 ms for the larger
fixture. The larger result remains above the target of 500 ms. Host parity
also passed with undefined-behavior sanitization.

## H100 qualification

Configure the matched Release SM90 builds with the same toolchain and
compiler cache, native CUDA stationary/Hessian AOT enabled, and the same
factorized Hessian AOT inventory, covering s/p/d and full, short and long
range for the leaf regression suite. Match the HORM B3LYP stationary profile.
Build the `generativeqc`, `generativeqc_ks_wb97mv_hessian_probe`,
`generativeqc_cuda_wb97mv_nuclear_jk_probe`, and
`generativeqc_ks_wb97mv_grid_probe` targets. Run the Hessian probe in
`factored-admission` mode. Within a finite H100 allocation run
`tests/python/test_native_wb97mv_nuclear_jk.py`,
`tests/python/test_semilocal_cartesian_hessian_cuda.py`, and
`tests/python/test_native_hessian_budget.py`. Set the native library and
the two J/K and KS-grid probe environment paths, and set
`GENERATIVEQC_WB97MV_HESSIAN_CUDA_TEST=1`.

For both libraries run the HORM `gqc_hessian.py` driver with
`--ids 946,24151 --method b3lyp-rks --mode direct --representation spherical
--grid-gib 32 --integral-gib 16 --device-gib 64` and identical sample and
basis files. Compare the saved raw `.npy` arrays byte for byte and all native
receipt values other than elapsed time. Retain both library hashes and full
endpoint timings. Collect a separate `GENERATIVEQC_DF_TRACE` run per arm,
then compare the inventory and bind regions and their counters without
adding the enclosing prepare interval a second time. Host-only verification
cannot establish the H100 latency goal or CUDA numerical parity.

## Revisit when

If the H100 host timing still misses the target, profile the volume of
device-ready group and CSR writes per window before moving an integer
descriptor producer to the device. Recheck complete endpoint timings under
the same lease, work budget, and numerical gate for that change.
