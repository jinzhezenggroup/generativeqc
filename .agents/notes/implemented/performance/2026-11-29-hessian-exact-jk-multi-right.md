# Dense exact J/K generated multi-right source sweep

Status: implemented
Date: 2026-11-29

## Problem

C2 removed repeated owner scans and improved the local AO fold. The dense
frozen sweep still rebuilt the same primitive Cartesian ERI jet once per
incident non-anchor atom-axis. In the H100 B3LYP/6-31G* spherical audit, this
averaged 6.18 visits on HORM 946 and 6.85 visits on 24151. The corresponding
directional primitive counts were 442,070,949 and 950,687,505.

## Decision

Emit one full-range s/p/d primitive from the existing scalar Hermite/Boys
algebra and Graph AD. Store the two pair-separation partials per Cartesian
axis and the three Coulomb-separation partials in their natural nine-coordinate
basis. The generated product rules accumulate every ordered mixed entry. An
affine incidence lift emits 12 mathematical left slots for each independent
right atom-axis, including all moving slots of a repeated physical atom.
Distinct coincident atoms keep distinct incidences.

A bounded CUDA block streams each canonical Cartesian component's primitive
rows through 15,488 bytes of shared storage. Each field sums in order within
the incumbent radial chunks, then merges the rounded chunks in order. A window
emits one value, 12 left partials and 36 mixed fields per non-anchor atom per
component. C2's AO projection reads the selected lane using its canonical
Cartesian and left-slot mappings. The owner fold adds each result to its
column and subtracts the same increment from the window's anchor column.

Only windows with a common anchor and a complete linked mixed callback can
take this route. An admitted window reuses the invalidated directional jet
slot and puts remaining complete sources and descriptors in one reusable
exact-arena slot. The internal mixed cap is 256 MiB for the stationary
Hessian. Admission also accounts for the incumbent projection, owner staging
and batch limits. The stationary owner reserves the private output table
together with the source before funding other optional consumers. Pre-bind
arena or table allocation refusal can replan with C2. Ineligible windows
use C2 and certificate inputs follow their existing route.

The caller's byte lease can exceed available device memory. If the mixed
source and table allocate but the enclosing Hessian arena does not, discard
the candidate and retry preparation once with mixed scratch disabled. Rebuild
the grid and one-electron admission as well: both used the remaining lease
after the mixed reservation. The incumbent optional table, if eligible, then
competes for device memory only after the Hessian arena is backed.

## Invariants

- Both schedules use FP64 and fixed-order numerical sums with exclusive
  output ownership. Shared/tail slots are reused in producer-stream order.
- Full-range exchange, normalized spherical projection, spin weights and the
  left/right index conventions use the incumbent C2 consumers.
- One-site sources emit no frozen derivatives. The omitted atom is recovered
  from window increments. Raw Hessians receive no post-hoc symmetrization.
- The table stays private until the transaction's sticky audit and live-source
  checks succeed. A late launch error cannot request a silent replay.
- The largest derivative object is window-local. The full molecular frozen
  table holds contracted Fock and HVP data.

## Expected work change

If every multisite window is admitted, the audit census estimates 71,553,511
and 138,732,315 primitive Cartesian visits for 946 and 24151, about 84% and 85%
below C2. Each admitted window submits one descriptor bind and one producer.
The fallback windows still pay their per-column primitive work. These are work
estimates. Neither the proportion admitted nor the H100 endpoint gain has
been measured.

`exact_primitive_components` continues to count primitive-component visits.
A mixed producer visit counts once even when it emits multiple columns.
`exact_frozen_mixed_right_lanes` counts emitted 12-field JVP vectors before
radial contraction. Under full admission this count should match the C2
directional census for the dense sweep. On accepted transactions,
`exact_primitive_geometry_evaluations` counts ERI geometry/Boys binds and
counts a C2 prepared geometry record at fill time. The separate certified
contracted-Coulomb route has a different work model and is outside this
geometry counter. Window/source counts identify mixed admission, and
`exact_frozen_multi_right_bytes` reports extra arena bytes beyond the borrowed
resident slot.

The audit estimates roughly 239 and 219 MiB of contracted fields at its
largest windows before resident reuse. The candidate retains one reusable tail
and streams radial rows without retaining per-chunk jets. These are census
estimates, with runtime admission determined by the charged arena.

## Rejected alternatives

- Calling the single-right primitive repeatedly inside one CUDA launch still
  rebuilds radial geometry and factor work.
- Retaining all canonical mixed jets across the molecule adds a four-index
  derivative store and makes the memory bound depend on the full census.
- Keeping wide partials for every radial chunk increases simultaneous storage
  even though each field can fold incrementally in its existing order.
- Emitting dedicated CUDA instantiations for every tile or owner partition
  multiplies compile work. The shared s/p/d producer is bounded through total
  degree eight. Higher-angular windows use the per-column implementation.
- Shrinking the incumbent projection windows to fit mixed jets would
  change the C2 reduction partition and upload cadence. This implementation
  keeps their boundaries and falls back if a complete window cannot fit.

## H100 evidence

All runs used one H100 80GB with B3LYP/6-31G* spherical, Direct FP64, Treutler
level 3 and the explicit wide lease, at master `bf0b29d30`. Master refuses the
16 HORM molecules, so the endpoint measurements stack this change on the
wide-lease admission (#3362), the large-grid Becke routing change and the local
fold change it builds on. Each arm ran in paired fresh processes.

| | Local fold only | With this change |
| --- | ---: | ---: |
| Warm endpoint range (s) | 32.5–95.0 | 18.9–58.2 |
| 946, 8 atoms (s) | 32.5 | 18.9 |
| 24151, 15 atoms (s) | 80.2 | 50.7 |
| 946 `exact_primitive_components` | 442,070,949 | 71,553,511 |

- Endpoint time dropped by 31–43% per molecule.
- On 946 and 24151, primitive visits equal the full-admission census
  (71,553,511 and 138,732,315), so every multisite window took the mixed route.
- Raw Hessians differ by at most `2.3e-13 Eh/bohr^2`. Induced Fock actions and
  grid mixed contractions are unchanged.
- The rebased build reproduces the pre-#3303 build to at most `2.7e-13 Eh/bohr^2`,
  with identical work and timing within 3%.
- `factorized_multi_right_kernel` (SM90) uses 255 registers, a 3,264-byte stack
  frame and 16,512 bytes of static shared memory. Spill and local-memory traffic
  have not been profiled separately.

Tests on `bf0b29d30`, with a factorized s/p/d full-range Hessian AOT inventory:

- The 24 generated multi-right lane comparisons in `test_factorized_second.py`
  pass.
- `test_native_wb97mv_nuclear_jk.py`, the host segment test and
  `test_hessian_aot_cuda.py` give 74 passed, 52 failed and 4 skipped. The 52
  failures are the same tests that fail on unmodified master and on the local
  fold change with this inventory. They need long- or short-range tiles or l = 3
  entries.

## Revisit when

Revisit the cutoff or tile shape if any angular class loses endpoint time,
material local-memory traffic dominates the wider kernel, or a material
fraction of the workload falls back. Revisit the affine composition if its
rounding changes exceed the existing raw-column and independent derivative
gates.

The [shared primitive workspace](2026-12-01-hessian-exact-jk-frozen-sweep.md)
updates CUDA producer storage while preserving the multi-right and radial orders.

The [wide-lease admission](2026-12-02-hessian-exact-jk-wide-mixed-admission.md) updates the default mixed footprint
cap for the explicit wide exact J/K retry.
