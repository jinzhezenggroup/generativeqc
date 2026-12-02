# Dense exact nuclear J/K local folding and active-owner segments

Status: implemented
Date: 2026-11-29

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

## H100 evidence

All runs used one H100 80GB with B3LYP/6-31G* spherical, Direct FP64, Treutler
level 3 and the explicit wide lease. The 16 molecules have 8–15 atoms and 72–96
AOs. Master refuses them, so the endpoint measurements stack this change on the
wide-lease admission (#3362) and the large-grid Becke routing change, at master
`bf0b29d30`. Each arm ran in paired fresh processes.

| | Without this change | With this change |
| --- | ---: | ---: |
| Warm endpoint range (s) | 47.0–137.3 | 32.5–95.0 |
| 946, 8 atoms (s) | 47.0 | 32.5 |
| 24151, 15 atoms (s) | 115.7 | 80.2 |

- Endpoint time dropped by 27–33% per molecule. The audit estimated savings of
  7–11 s for 946 and 18–28 s for 24151. The measured savings were about 14 s and
  35 s.
- Raw Hessians differ by at most `2.3e-13 Eh/bohr^2`. `exact_primitive_components`,
  induced Fock actions and grid mixed contractions are identical, as required.
- The rebased change reproduces the pre-#3303 build (`1af953ff6` stacked)
  to at most `2.8e-13 Eh/bohr^2` on all 16 molecules, with identical work and
  timing within 1%. An earlier two-repetition run on that build gave
  46.9–137.7 s against 32.6–95.3 s.
- On base alone, the 6-atom 6-31G* water dimer is admitted. Without the lease,
  this change takes the generic reducer: the raw matrices are identical and the
  times unchanged. With the lease, the new reducer is used: raw differences are
  about `1e-14`, and the warm time is unchanged at 9.6–9.7 s because exact
  derivative work is a small part of that endpoint.

Tests on `bf0b29d30`, with a factorized s/p/d full-range Hessian AOT inventory and
`GENERATIVEQC_LARGE_CAPACITY_TESTS=1`:

- `test_native_wb97mv_nuclear_jk.py`, the host segment test and
  `test_hessian_aot_cuda.py` give 72 passed, 52 failed and 4 skipped. Unmodified
  master gives 68 passed, 52 failed and 4 skipped, and its 52 failures are
  exactly the same tests. They need long- or short-range four-center ERI tiles
  or higher angular entries that this inventory lacks.
- The four new C2 cases and the #3303 indexed cases with shell centers 0, 255,
  256 and 511 pass.

The first H100 run found a probe lifecycle bug, not a production bug. The probe
revoked the lease on the final authentication of one sweep, then reused the
prepared response for the next sweep. Authentication correctly clears the ready
flag on revocation. The probe now tests the sticky density audit with a live
lease, then checks late revocation and the rejection of further submissions.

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

The [fused local fold](2026-12-01-hessian-exact-jk-frozen-sweep.md)
supersedes the separate device fold launch while preserving the segment layout.
