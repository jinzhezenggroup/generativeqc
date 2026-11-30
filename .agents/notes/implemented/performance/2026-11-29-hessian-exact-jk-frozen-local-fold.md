# Dense exact nuclear J/K local folding and active-owner segments

Implemented in the C2 patch on 2026-11-29. H100 qualification is pending.

## Problem

In the B3LYP/6-31G* audit, the generic frozen-column reducer launched 2,631
times for 8 atoms and 76 AOs, and 12,162 times for 15 atoms and 90 AOs. A warp
searched its CSR for the current projection interval, traversed entries for
inactive right atoms, and gathered strided public AO fields for every live
incidence. Inactive entries accounted for an estimated 65% and 81% of scans.
The profiled reducer phases took 15.0 and 37.3 seconds on H100.

## Decision

Use the existing normalized AO projection and generated derivative maps to
emit only directional Fock and HVP fields. Preserve the small shared-memory
fold and the single-quartet path. In a window containing a larger group, use a
separate fold from a field plane in the existing `41 * quartets` slot. Each
group reserves at most `20 * quartets` FP64 field values and at most
`20 * quartets` local slots. The radial fold releases this scratch on the same
stream before projection begins.

While staging a source window, traverse its owner CSR in group and incidence
order to build sparse, nonempty segments for each projection interval and active
right atom. The three axes share the lists. One reusable device slot and its
simultaneous host list and construction scratch fit under the exact workspace,
batch and owner-list allowances. An upload event protects host lifetime. A
window that exceeds the count, offset or storage bounds, or whose optional
host allocation fails, takes the already admitted generic reducer. The planner
chooses the integral producer and radial dispatch before reserving these lists.

## Invariants and qualification

- Keep the canonical source census, projection interval boundaries, anchor
  selection, primitive producer and slot permutations. The candidate and
  generic dense sweeps must report identical `exact_primitive_components`.
- Keep accumulation in FP64, with one writer per incidence and per segment
  output. Sum Fock incidences in lexicographic rest-AO order and HVP incidences
  in quartet-then-matching-slot order. Apply the same increment to the right
  column and, with opposite sign, its translation anchor.
- Compaction assigns lanes relative to the segment. The fixed 32-lane tree can
  reassociate the old CSR sum. Qualify all raw Fock and HVP columns at the
  neighbouring `3e-12 * (1 + abs(reference))` tolerance both against the generic
  sweep and against the private column replay. Verify repeatability, translation
  sums, and the endpoint's existing independent Hessian gates on H100.
- Keep the checkout's frozen table transaction and live-owner gates. Failed
  submissions and sticky numerical failures leave the private table ineligible
  for publication.

## Expected work change

The audit estimates global entry scans of **871M → about 307M** and
**5.63B → about 1.09B** for the two workloads, before any reduction in empty
owner launches. These are census estimates for admitted windows. They exclude
host index construction, uploads, and the field and local-fold traffic. The
trace reports frozen field values, local partials, active segments and separate
fold launches. Profile the projection and separate fold kernels individually,
then compare complete untraced SCF + Hessian wall time and peak memory.

## H100 test follow-up

The first H100 run at `ae9e64708` used a factorized s/p/d full-range inventory.
The two multisite C2 probes reported `cudaErrorInvalidResourceHandle`. The
probe intentionally revoked the lease on the final authentication of one
sweep, then restored the mock callback's counter and submitted the bad-density
sweep through the same prepared response. Authentication clears the response's
ready flag on revocation. A new preparation is required to use that response
again. The probe now tests the sticky density audit with a live lease, restores
valid density response weights, and checks late revocation and rejection of
subsequent submissions. The production lease and stream checks still apply.

All 44 shared failures in the baseline and candidate logs are explained by
missing registered radial tiles. Forty require long-range four-center ERIs and
four require short-range four-center ERIs. The new C2 cases require only the
already present full-range ERI closure through d. Rerun them on H100 to qualify
the corrected probe sequence.

## Rejected alternatives

- A full shared dddd plane needs about 98 KiB at 20 FP64 fields per quartet.
  The reused global slot avoids making this a CTA shared-memory requirement.
- Building only active lists would leave the nested AO gathers in the global
  reducer. Retaining every window's expanded lists on the host would scale with
  the complete source census.
- Keeping the old lane assignment through inactive CSR gaps would require
  additional indexing or empty-lane traversal. The compacted tree keeps the
  sparse gather simple and makes numerical parity an explicit gate.

## Rebase over #3303

The active-owner segment reducer supersedes the packed atom/offset records in
[the #3303 decision](2026-11-30-frozen-owner-index-width.md). Segment owners
store checked 32-bit output indices. Their entries store checked 32-bit offsets
relative to each projection run. Host staging tests the full atom IDs and
chooses the active-atom bitmap by window scratch capacity, with sorted sparse
collection as a fallback. Both produce the same ascending right-atom list.
The bounded generic reduction remains the fallback for windows whose segment
lists do not fit.

Keep the 512-atom #3303 fixture with shell centers 0, 255, 256 and 511. With
`GENERATIVEQC_LARGE_CAPACITY_TESTS=1`, all four indexed cases must exercise
active-owner segments in both retained host metadata and bounded host replay.
Their raw tables must be bitwise equal with equal work, zero columns at empty
centers, and the existing unscreened directional comparison at `1e-13`.
The spherical d probes also require byte-for-byte raw-table comparison against
C2 at `1af953ff6` with identical inputs and build settings.

## Revisit when

Revisit after H100 profiling if list construction or upload fences delay the
endpoint, large windows frequently fall back, or the global field and HVP fold
dominate the recovered reducer time. Measure per-window admission, DRAM/L2
traffic, registers, spills and occupancy before choosing a different tile.
Revisit lane assignment if cancellation exceeds the raw-column tolerance.

## Reference

`horm-hessian/benchmarks/results/horm-hessian-pilot-20261128/audit-exact-jk-5ed5fd4b5.md`,
sections 2–3. The kernel observations and scan estimates refer to the audit's
baseline scope.
