# Production compact DF checkpoint

The three production branches share a workload check and independently
descend from master `8db4702de`. The combined tree is the clean merge of
those branches. Automatic controls the production paths. The combined
source contains no resident AO extension or diagnostic policy switches.
[Source union and branch heads](source-union.json) · [Source reach](REACH.md)

| Change | Pushed branch | Head |
| --- | --- | --- |
| A. Packed storage | `perf/cuda-compact-range-df-storage` | `ad880583d` |
| B. Spectral force panel | `perf/cuda-compact-erf-force-panels` | `c87892851` |
| C. XC tiles and indexed Vxc | `perf/cuda-compact-range-df-xc` | `025f36cd4` |

[Storage PR draft](pr-drafts/storage-nprime.md) · [Force panel PR draft](pr-drafts/f4-spectral-tile.md) · [XC PR draft](pr-drafts/compact-fitted-xc.md)

## Build identity

| Build | Revision | Library SHA-256 | Native identity | sccache hits / misses |
| --- | --- | --- | --- | ---: |
| Master | `8db4702deec08a798eca0f99a1aa8fc314a2f87e` | `11a2acdcf4049414094c18b049873dedc5e9ac5fc86ea1e2637c9eec7590d85b` | `83dd5720e572d4d413eb3e4990d0b2c6beb1e11915aab57293811566639aec80` | 367 / 46 |
| Combined | `ca1ba1cc09badb4c49d78b3c65b923a43d9076de` | `fce1e697b8a968c8a457c4ec19ef208376918fbcbe4e53f4d79c745892c750a1` | `51f48f428841a229c19ca43e7feb118782d34c25048c9e8a6b33823fb13ade96` | 99 / 306 |

Both builds used sccache 0.16.0, with zero requests, hits and misses in each
before-stat receipt. The local snapshot readback matched the build on both
libraries. The build recorded AOT audit PASS for each.
[Master build](build-master/build.json) · [Master readback](build-master/snapshot-native-readback.json) · [Master cache before](build-master/cache-before.log) · [Master cache after](build-master/cache-after.log) · [Combined build](build-combined/build.json) · [Combined readback](build-combined/snapshot-native-readback.json) · [Combined cache before](build-combined/cache-before.log) · [Combined cache after](build-combined/cache-after.log)

## Host checks

The qz probe exercised the exact envelope boundaries, explicit resource
contracts, the one-byte-short paired-owner quote, and the 8,192→4,096
descent with the incumbent provider. Its first compile could not load the
private toolchain's `libisl.so.23`. Adding the extracted runtime library
directory let the same source compile and every assertion pass.
[Host probe](../../production-envelope/policy-probe.cpp) · [qz output](host-policy-qz.txt)

The registered worker and selected tune fixture passed launch checks on
qz. The selected tune stream is absent from both held-out blocks and all
four coordinate hashes match its counted manifest entries.
[Worker inputs](drivers-and-worker-fixture-qz.txt)

## Automatic H100 engagement

Every one of the 42 registered control-levels matched D10's resolved owners,
rank, packed pair and raw generation counts, erf decision, force route,
spectral panel and both XC tiles. The radial route, convergence, iterations
and physical Fock counts matched. All controls passed the frozen
operator-matched energy and force caps.

| Level | Route | Controls | SCF / force tile | Physical builds | Largest energy error (Eh) | Largest force-component error (Eh/Bohr) | Peak sampled bytes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| L3 | Fitted erf | 8 | 8192 / 8192 | 99 | 6.245699069040711e-9 | 4.660679655377198e-6 | 2672820224 |
| L3 | Exact erf after refusal | 13 | 4096 / 1024 | 179 | 1.609237187949475e-10 | 5.102474601503815e-6 | 16123953152 |
| L5 | Fitted erf | 8 | 8192 / 8192 | 99 | 6.245386430236977e-9 | 4.796882365376565e-6 | 2697986048 |
| L5 | Exact erf after refusal | 13 | 4096 / 1024 | 179 | 1.6194690033444203e-10 | 5.065184242702969e-6 | 16151216128 |

Both fit owners used packed-single on the fitted calls. The exact calls
prepared the full-range packed owner and refused the erf candidate before
a fitted tensor was materialized. All exact calls reused the canonical
exact values. Fitted erf used 376- or 512-column spectral panels with the
incumbent retained ranks.

Indexed FP64 Vxc served all 198 physical builds of the fitted controls,
using at most 100,782,368 bytes for the provider and matrix. All 358 exact
builds used the incumbent generated potential. The bound point program
was `method-ir-semilocal` with its single-point launcher present and its
batch launcher null on both routes.
[Per-control receipts](engagement/engagement.json.gz) · [Grouped results](engagement/summary.json) · [Archive checksum](engagement/raw.sha256)

## Synthetic negatives

Six constructed systems and request variants matched master on the device.
They retained the same owner storage, radial route, XC tiles, spectral
panel and Vxc allowance. The global hybrid, nonlocal functional, fitted
pure GGA, explicit-layout and caller-budget cases each had 72 orbital AOs
and 452 auxiliary functions. The outside-shape case had 36 and 226.
The pure-GGA check exercised energy preparation and SCF. The other cases
also exercised forces. The qz host probe covered the other boundary
sizes, explicit capacity, and both one-byte-short resource cases.
[Device negatives](negatives/negatives.json.gz) · [Host probe](host-policy-qz.txt)

## Direct checks

Frames 1941 and 9 matched master at L3 and L5. Each call executed the
incumbent 4,096-point SCF tile and the 1,024-point force tile. The
geometry-only Rys engine recomputed erf once per physical build. The
counts were 12 on frame 1941 and 14 on frame 9 at each level. None of the
three new rules engaged.

The largest build-to-build differences were 1.7053025658242404e-13 Eh
and 2.8421709430404007e-13 Eh/Bohr. The combined build's largest
operator-matched oracle deviations were 1.4949819160392508e-10 Eh
and 4.728341006843273e-6 Eh/Bohr, inside the frozen caps.
[Direct selections and agreement](direct/direct.json.gz)

## Registered worker

The unchanged worker with SHA-256
`8619baf35b4386dce74acd89f28ba0fb04f68c9667f2a679d6ba8539c7a2b2de`
returned four counted tune configurations at L3 and four at L5. The first
call at each level had process-cold caches. The other three calls were
cache-warm within the same process.

Both radial owners stayed packed-single on all eight calls. Each used a
512-column spectral force panel, an 8,192-point SCF tile and an 8,192-point
force tile. The bound `method-ir-semilocal` point launcher had a null
batch callback, and indexed FP64 Vxc served all 98 physical builds. At
each level the four outputs reported 11, 14, 13 and 11 physical builds,
all in the strict stage. Mixed and post-SCF counts were zero and there
were no diagnostic errors. All eight passed the tune QC gates.
[Membership](worker/membership.json) · [L3 receipts](worker/l3-engagement.json) · [L5 receipts](worker/l5-engagement.json)

## Checkpoint

The no-switch build passed all four device stages and the qz host probes.
Addendum 11 used 0.635278 H100 card-hours, bringing Round 2 to 12.902222.
At the checkpoint readback the notebook had 2 h 31 min 57 s left to the
GPU work cutoff and 2 h 54 min 14 s left to the platform cap. Raw trace
archives remain on qz and their checksums are recorded alongside the
derived receipts.
[Windows and status](CARD-HOURS.md)

The three pushed branches and the PR drafts are ready for Claude's
review. The entry-gate campaigns and PR opening await that review.
