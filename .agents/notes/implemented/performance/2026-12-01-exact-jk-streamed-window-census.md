# Decision: Admit exact J/K windows before building their descriptors

Status: implemented
Date: 2026-12-01

## Problem

E2's stable host ordering costs about 0.66 s for the 813,450-source HORM
24151 shape on a Mac. The H100 host is about 3.8 times slower per thread.
The eager inventory and bind occur before submitting the frozen sweep.
Ordinary and certified attempts precede the wide unscreened retry.

## Decision

Use a compact admission census followed by a one-window-ahead host
producer for the wide unscreened dense Hessian retry. The compact path
is bounded to one full-range RKS operator, up to 64 shells and atoms,
s/p/d shells with at most 16 primitives, and up to 4096 canonical
sources per window with a 64-primitive radial tile. Measure each
canonical source once for the additive work and workspace extents.
Its symmetry orbit supplies the ordered multiplicity, AO incidence
counts, and angular closures. Measure projection runs in ordered row
order when a single run cannot fit. Measure frozen-owner, mixed-right,
and active-index storage with the same admission rules as the eager
planner. A window needing a split or a diagnostic goes through the
ordered planner with descriptor construction disabled. It keeps the
original recursive split and refusal precedence.

Keep the canonical inputs and the successful layout for each admitted
window. Materialize the full window through the existing E2 ordered
planner and check its layout against the census before upload. Pack the
next window while the current window's sweep runs. Keep the current
host descriptors and segmented fold data alive until the upload event
completes. The producer uses the same CUDA stream and reuses the
admitted device arena. The CPU holds at most two fully materialized
windows during the sweep. Successful preparation admits the device
arena. During dense enqueue, windows with active atoms still allocate
host descriptors and upload staging as they are materialized. A required
host allocation failure returns `cudaErrorMemoryAllocation` and invalidates
the private table. Allocating this storage on demand keeps full descriptors
out of preparation and preserves the one-window-ahead sweep.

Prepared CUDA resource scopes set the host worker limit to one and
bind the device ledger and capacity promise through thread-local state.
The submitting worker performs every census, allocation, CUDA call,
and fence. It can execute CPU instructions while CUDA executes its
previous submissions. No host worker, auxiliary device stream, or
device workspace is introduced.

## Invariants

Retain master window boundaries and visitation order, translation
anchors, active atoms, compiler tile order, source ordinals, derivative
permutations, batches, CSR order, and FP64 contractions. Admission
still completes the entire census before the source is bound. Keep the
ordinary attempt, certified attempt, and wide retry in their original
order and apply the original caps. The retention check includes each
window's padded device tile block from its admitted layout. A fully
admitted retained tail uses the eager plan. The owner completes eager
host binding during preparation if the frozen table cannot be retained,
preserving allocation-free directional actions under this policy.

## Alternatives considered

A GPU census would need a new device-side stable descriptor writer and
a staging allocation before the workspace was quoted. Overlap with
earlier Hessian preparation would depend on pending GPU work across
existing synchronization and lease decisions. The frozen sweep
already provides repeatable independent work after each window's
descriptor upload, and the compact census addresses the initial
serial gap.

## Evidence

Run the opt-in historical comparison with the repository's Python, a
C++20 compiler, and a compiler cache.

    python tools/exact_jk_window_inventory.py --baseline 079cca768
    python tools/exact_jk_window_inventory.py --baseline 079cca768 --horm-shape 946
    python tools/exact_jk_window_inventory.py --baseline 079cca768 --horm-shape 24151

The probe extracts the planner at master 079cca768 and compares its
descriptors with the checkout's materialized descriptors field by field.
It covers exact and one-short caps, recursive splitting,
certified versus unscreened sources, retained windows, active and
mixed metadata, and the binding descriptors. The permanent host pytest
probe compares eager and streamed windows built by the current planner
and checks the census totals and admission limits. Run it with
`python -m pytest tests/python/test_exact_jk_window_inventory.py`.

The CUDA leaf probe extends the restricted spherical d fixture to
compare the eager and
deferred private tables byte for byte, along with the entire J/K work
receipt. The factored-admission probe verifies the attempt order and
arena-size equality with the linked AOT programs.

Add `--benchmark 3` to measure upfront inventory and host packing in
fresh processes. Mac runs give roughly 27 ms for the 946 shell fixture,
35 ms for the 336,610-source proxy, and 24 ms for the 24151 shell
fixture. The 946 shell fixture has 222,111 canonical sources. Applying
the supplied host ratio gives roughly 0.10–0.13 s before the first
window for the 946 proxies and 0.09 s for 24151. These figures exclude
GPU binding and gaps between windows. Measure the actual exposed idle
time with a CUDA timeline, including the first window and any later
gaps. The H100 goal is under about 0.3 s of total exposed host time for
24151.

## H100 qualification

Use matched Release SM90 builds of master 079cca768, E2, and E2b.
Enable CUDA, native stationary CUDA, Hessian AOT leaves, and the native
test targets. Keep the same B3LYP profile and factorized Hessian
inventory with s/p/d orbital closure and full, short, and long range
across arms. Use the verified compiler cache and retain its statistics.

    cmake --build "$B" --target generativeqc generativeqc_stationary_force_manifest \
      generativeqc_ks_wb97mv_hessian_probe generativeqc_cuda_wb97mv_nuclear_jk_probe \
      generativeqc_ks_wb97mv_grid_probe generativeqc_cuda_wb97mv_jk_closure_tests
    "$B/generativeqc_ks_wb97mv_hessian_probe" factored-admission
    ctest --test-dir "$B" -R '^cuda_wb97mv_jk_host_closure$' --output-on-failure

Within a finite H100 allocation, export `PYTHONPATH=python:tests/python:.`,
`GENERATIVEQC_LIBRARY="$B/libgenerativeqc.so"`,
`GENERATIVEQC_CUDA_WB97MV_NUCLEAR_JK_PROBE="$B/generativeqc_cuda_wb97mv_nuclear_jk_probe"`,
`GENERATIVEQC_KS_WB97MV_GRID_PROBE="$B/generativeqc_ks_wb97mv_grid_probe"`,
and `GENERATIVEQC_WB97MV_HESSIAN_CUDA_TEST=1`. Run

    python -m pytest -q tests/python/test_native_wb97mv_nuclear_jk.py \
      tests/python/test_semilocal_cartesian_hessian_cuda.py \
      tests/python/test_native_hessian_budget.py

Run the HORM driver with the same sample/basis files and
`--ids 946,24151 --method b3lyp-rks --mode direct --representation spherical
--grid-gib 32 --integral-gib 16 --device-gib 64`. Require successful
calls with byte-identical `H-946-call0.npy` and `H-24151-call1.npy`
and identical native work receipts. Record source and loaded binary
identities. Alternate arms for untraced end-to-end timing. In a separate
trace, use `GENERATIVEQC_DF_TRACE` for the inventory, bind, and frozen
sources scopes and Nsight Systems to measure exposed device-idle gaps.
The host-only probe validates descriptor parity and the measured
serial saving. Real-device bitwise and latency acceptance are pending.

## References

- [E2 window descriptor ordering](2026-12-01-exact-jk-window-inventory.md)
- `src/runtime/resource_ledger.hpp`
