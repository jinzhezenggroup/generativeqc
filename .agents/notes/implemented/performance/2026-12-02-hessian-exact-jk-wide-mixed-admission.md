# Decision: Use the wide exact J/K batch lease for mixed window admission

Status: implemented
Date: 2026-12-02

## Problem

The stationary Hessian applied its ordinary 256 MiB mixed-footprint cap to the
explicit wide exact J/K retry. HORM 6482 uses 6-31G* spherical shells on six
heavy atoms and six hydrogens. Two of its 176 active windows exceed that cap.
The original host planner quotes 275,298,816 and 270,436,608 bytes for their
full footprints, including borrowed resident jets. Their incremental tails
are 207,640,576 and 205,410,304 bytes. Both fit the 232,396,768-byte spare lease
after the incumbent layout and live owner staging are charged. All active
windows have a common anchor and a complete mixed callback.

| HORM sample | Old mixed | Footprint cap | Arena/batch/owner lease | Anchor | Callback | Extent | Inactive |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 6482 (96 AOs) | 174 | 2 | 0 | 0 | 0 | 0 | 1 |
| 24151 (90 AOs) | 207 | 0 | 0 | 0 | 0 | 0 | 1 |

The frozen table for 6482 takes 2,664,576 bytes. Its coexistence with the
source is checked by the Hessian owner before the mixed route can execute
the sweep.

## Decision

In the explicit wide canonical retry, use its existing batch lease (384 MiB)
as the default cap on the full mixed footprint. Keep the 256 MiB default in
the ordinary profile and honor explicit mixed footprint controls, including
zero. The planner still charges the incremental tail, including source
descriptors, against the remaining integral arena and batch leases after
accounting for live owner staging. The Hessian owner still checks the private
table and can retry with the mixed producer disabled if its allocation or an
enclosing device allocation is refused.

The native exact J/K work struct counts mixed and per-column directional
windows, and the optional component trace reports both. One-site windows emit
neither count. The public C, CLI and Python receipts are unchanged; a later
change can expose these counters if needed.

## Rejected alternatives

Producer sub-batches and smaller projection windows would change scheduling
and incur additional producer or projection work. The measured incremental
tails already fit in the leased arena using the current window boundaries.

## Invariants

- The canonical census and existing source, primitive, projection and
  reduction work bounds apply before optional mixed admission.
- FP64, radial chunk order, projection intervals, anchor recovery and
  transaction publication follow the existing implementation.
- A refused window keeps the incumbent per-column jets. A late execution
  or audit failure invalidates the private table.

## Evidence

The host test runs the production planner on both shell shapes with a full
s/p/d AOT stub and tests a compact d/d window at its exact and one-byte-short
integral leases. Run
`python -m pytest -q -s tests/python/test_host_frozen_jk_mixed_admission.py`.

The host census predicts that 6482 will execute 176 mixed windows and zero
directional windows. Primitive-component visits should drop from 202,994,193
to 179,649,873. The largest incremental tail rises from 198,911,488 to
207,640,576 bytes, or about 8.3 MiB. Sample 24151 stays at 207 mixed windows
and 138,732,315 visits. These numbers describe the planner and semantic work.

On H100, run the native J/K probe through
`test_frozen_mixed_window_lease_and_raw_columns` and the existing spherical-d
segmented and multi-right regressions. Compare raw HORM Hessians against a
source-matched build with the mixed producer disabled and require a maximum
absolute difference of 1e-12 Eh/bohr^2 for every sample. Re-run 6482, 47464,
10055 and the 24151 control under the same Direct FP64 B3LYP/6-31G* spherical
Treutler level 3 settings and the 64/16/32 GiB device/integral/grid leases.
Record both window counters, primitive visits, frozen-sweep launches and time,
and paired complete endpoint wall time. CUDA numerical and timing evidence
requires that run.

## References

- [Original multi-right admission and FP64 reduction order](2026-11-29-hessian-exact-jk-multi-right.md)
- [Shared primitive workspace and fused local fold](2026-12-01-hessian-exact-jk-frozen-sweep.md)
