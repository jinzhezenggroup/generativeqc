# Rebased compact DF qualification

The shared base is master `a0db0526fecd6c9bab2a9299e3a4987081f16b7e`
at the recorded fetch on `2026-12-06T22:02:03Z`.
The previously pushed qualification branches remain available. The new
rebased refs carry the previously approved scope with B limited to the
packed-single erf owner selected by A. The combined tree is the verified
union of rebased B and C. B includes A as its base. No R1 code is in the
combined build. [Source union](source-union.json) · [Reach](REACH.md)

| Change | Pushed branch | Local and remote head |
| --- | --- | --- |
| A | `perf/cuda-compact-range-df-storage-rebased` | `416184c89f401dffbbf327dd8545e91d1efd5a2f` |
| B | `perf/cuda-compact-erf-force-panels-rebased` | `1fb805bef4d6b5cf29cd86ec830c5e6fe7129f27` |
| C | `perf/cuda-compact-range-df-xc-rebased` | `ca25faffe3df59c721c6bcc3f9e57a6195e9a87e` |

[A storage draft](pr-drafts/storage-nprime.md) · [B spectral panel draft](pr-drafts/f4-spectral-tile.md) · [C compact XC draft](pr-drafts/compact-fitted-xc.md)

## Fresh snapshots

| Build | Source | Library SHA-256 | Native identity | sccache hits / misses | AOT audit |
| --- | --- | --- | --- | ---: | --- |
| Master | `a0db0526fecd6c9bab2a9299e3a4987081f16b7e` | `c275e8829bd2edf25af9edad335bb7bc4f1da57076cb89cd81c705efb3db50f5` | `2eb5606d3ce891e96fb889bfec2dbab5c74dacd05c4a7cec30c0836dbf66a17a` | 122 / 288 | PASS |
| Combined | `2dd4c24db2a887089dce58d369cde8d7c1e7e60a` | `958ca5fc56102e493bced2f7749a83ca9938acf660105ff2461e2d3c2e21cfcf` | `cae1792b45f475808a5ac5e6923688c9be5550ea659461a684ffa26997fe062b` | 127 / 283 | PASS |

The two container-local builds used sccache 0.16.0. Both before receipts
recorded zero hits and misses. The snapshot identity readback matched each
build. The engagement launcher checks both identities again before use.
[Master build](build-master/build.json) · [Master snapshot](build-master/snapshot-native-readback.json) · [Master cache before](build-master/cache-before.log) · [Master cache after](build-master/cache-after.log) · [Combined build](build-combined/build.json) · [Combined snapshot](build-combined/snapshot-native-readback.json) · [Combined cache before](build-combined/cache-before.log) · [Combined cache after](build-combined/cache-after.log)

## Host checks

The qz host probe covered the common envelope, spherical shell and size
bounds, explicit layouts and budgets, the one-byte-short joint quote,
the 8,192-point descent boundary and the unbatched provider requirement.
B rejected both a dense erf owner and a packed owner selected independently
by upstream streamed promotion. The route-report fixture exercised fitted,
exact, 8,192-point descent, warm rebase and missing-trace cases.
[Host results](host-policy-qz.txt) · [Driver checks](qz-driver-checks-v5.txt)

## H100 Automatic qualification

Both snapshots passed the frozen independent oracle acceptance on all 42
control-levels. The fitted branch uses GPU4PySCF DF as the oracle. The
refused branch uses the operator-matched GPU4PySCF calculation with a
fitted full-range owner and an exact erf correction. The DF limits are
4e-8 Eh and 5e-5 Eh/Bohr. Convergence, radial route, grid points, iterations
and physical Fock counts agreed with D10. No timing comparison was made.

| Grid | Route | Controls | Executed SCF / force tile | Physical Fock builds | Combined max abs ΔE (Eh) | Combined max abs ΔF (Eh/Bohr) | Sampled peak bytes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| L3 | Fitted erf | 8 | 8,192 / 8,192 | 99 | 6.23950314e-09 | 4.66083050e-06 | 2,647,654,400 |
| L3 | Exact erf after refusal | 13 | 4,096 / 1,024 | 179 | 1.62060587e-10 | 5.10247444e-06 | 16,123,953,152 |
| L5 | Fitted erf | 8 | 8,192 / 8,192 | 99 | 6.23933261e-09 | 4.79694219e-06 | 2,677,014,528 |
| L5 | Exact erf after refusal | 13 | 4,096 / 1,024 | 179 | 1.61605840e-10 | 5.06518385e-06 | 16,151,216,128 |

The largest combined-to-master deviations were 7.61701813e-11 Eh and
8.17096391e-11 Eh/Bohr. Master kept dense resident values at the
logical auxiliary height. A selected packed-single full-range values in
all 42 calls and packed-single erf values in all 16 admitted calls.
The 26 refusals materialized the full-range owner and kept the exact erf
replay and analytic force. Packing and raw generation counts matched D10.

#3579 is the source of the fitted storage and force-kernel differences. Its
stored erf height equals the retained rank (237–428). On frame 9,
for example, it reduces 743 rows to 428.
The fitted full-range height and both rank decisions match the D10 receipts.
The upstream bounded erf shell screen was enabled on every fitted call and
skipped zero recorded shell tasks in these controls. The upstream Hermite
metric derivative launched once per fitted call. The spectral response
and executed 376- or 512-column panel matched D10.

The unbatched method-ir-semilocal point launcher was bound throughout.
Indexed FP64 Vxc served all 198 fitted physical builds. The incumbent
generated provider served all 358 exact-route physical builds. The largest
provider-plus-matrix charge was 100,782,368 bytes.

[Per-control comparison](control-comparison.tsv) · [Oracle deltas and planner readback](engagement/engagement.json.gz) · [Summary and master agreement](engagement/summary.json) · [Raw archive checksum](engagement/raw.sha256) · [#3579 source analysis](OVERLAP-3579.md)

## Registered worker counter demonstration

The immutable worker SHA-256 is `8619baf35b4386dce74acd89f28ba0fb04f68c9667f2a679d6ba8539c7a2b2de`.
The same four counted tune geometries ran at each grid. Each grid used one
cold call followed by three cache-warm calls in the same process. All calls
passed tune QC and had a trace. An untimed wrapper supplied trace destinations
per call and preserved the worker code and its arguments.

| Runtime rule or outcome | L3 engaged / not engaged | L5 engaged / not engaged |
| --- | ---: | ---: |
| A full-range packed-single | 4 / 0 | 4 / 0 |
| A erf packed-single | 4 / 0 | 4 / 0 |
| B capacity-sized panel | 4 / 0 | 4 / 0 |
| C 8,192-point SCF tile | 4 / 0 | 4 / 0 |
| C matched 8,192-point force tile | 4 / 0 | 4 / 0 |
| C indexed Vxc | 4 / 0 | 4 / 0 |
| C eligible descent below 8,192 | 0 / 4 | 0 / 4 |

The executed force panel was 512 on all eight calls. The bound point program
was method-ir-semilocal, with its single-point launcher present and its batch
launcher null. Each grid reported 11, 14, 13 and 11 physical Fock builds by
configuration. All 49 builds per grid evaluated indexed Vxc, of which 25
were marked occupied_xc_provisional. No fixed-density warm-energy rebase
occurred. All 49 were strict-stage builds per grid. The mixed and post-SCF
stage counts were zero and the worker reported no diagnostic errors.

The final report groups traces by printed method, arm and grid. It reports
descent and missing traces explicitly and uses the final production ledger
to check coverage. These are tune-block demonstration counts.

[Membership and worker hash](worker/membership.json) · [Final-format counts](worker/counts.json) · [Precision fields](worker/worker-fields.json) · [L3 per-call readback](worker/l3-readback.jsonl) · [L5 per-call readback](worker/l5-readback.jsonl)

## Dense erf negative

The explicit-dense frame 9 call at L3 kept its two dense fitted owners, the
64-column erf response panel and the 4,096 / 1,024 SCF / force tiles.
B's capacity admission was false. It passed the fitted-route oracle
and all frozen gates. The upstream erf shell screen and single Hermite
metric launch were present even on this dense path.
[Forced-dense trace readback](dense/dense-negative.json.gz)

## Synthetic device negatives

The rebased comparison passed all six synthetic cases. The global hybrid,
nonlocal hybrid, pure-GGA, explicit-layout and caller-budget systems had
72 orbital AOs and 452 auxiliary functions. The outside-envelope case
had 36 and 226. Each retained the master storage, route, SCF tile and
potential provider. The force-enabled cases retained the master force
tile and panel. The pure-GGA case exercised energy preparation and SCF.
The qz host receipt supplies the explicit capacity and headroom boundary
checks, including the 8,192-to-4,096 descent.
[Synthetic traces and selections](negatives/negatives.json.gz) · [Host probe](host-policy-qz.txt)

## Direct controls

All four Direct control-levels matched the fresh master selections.
Each used the 4,096-point SCF tile and 1,024-point force tile. The
erf action used geometry-only Rys recomputation once per physical
build. Frames 1941 and 9 recorded 12 and 14 actions at each grid.
The trace reported no replay or engagement of A, B or C.

Against the independent Direct oracle, the largest energy and force
differences were 1.50578217e-10 Eh and
4.72834098e-06 Eh/Bohr. The maximum
new-build-to-master differences were 1.70530257e-13 Eh and
2.14939178e-13 Eh/Bohr.
[Direct route and oracle readback](direct/direct.json.gz)

## Review checkpoint

The source overlap, per-control differences, revised reach, scoped
PR drafts and final-format counter receipts are ready for Claude.
All device inputs were registered tune or development controls or
synthetic exclusion cases. The three production branches are pushed.
PR opening and the entry gate are pending Claude's review.

Addendum 12 used 0.968333 H100 card-hours. Round 2
totals 13.870556 H100 card-hours. The device was idle at the
checkpoint with 1 h 18 min 28 s to the working cutoff and 1 h 40 min 45 s
to the platform cap.
[Itemized windows](CARD-HOURS.md) · [Notebook readback](notebook-checkpoint.txt)
