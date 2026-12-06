# Addendum 8 measured stack checkpoint

**The measured stack misses the required L5 relative margin.** All-on passed the three projected criteria at both levels under both conventions. Its L5 relative x was 13.60907420% against 14.62994278%, a shortfall of 1.02086858 percentage points. The L5 absolute x of 17.57427114% is sensitivity evidence. Both conventions agree on all three criteria, so the conditional tune-stream A/B did not trigger. This closes Branch B at Claude's review checkpoint. [Projection](projection.json) · [Every arm under both conventions](MEASUREMENTS.md)

| Level | Convention | Tune point | Tune lower | Development point | Development 95% interval | x | Required x |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: |
| L3 | Relative | 1.4179218440 | 1.3534217446 | 1.3705534543 | [1.3513308031, 1.3896157609] | 18.46887007% | 14.15639297% |
| L3 | Absolute | 1.6051733870 | 1.5321553688 | 1.5426059180 | [1.5146513162, 1.5704693449] | 28.05630357% | 14.15639297% |
| L5 | Relative | 1.3106425513 | 1.2754599538 | 1.2840666432 | [1.2737296457, 1.2943994015] | 13.60907420% | 14.62994278% |
| L5 | Absolute | 1.3745389583 | 1.3376411398 | 1.3446558798 | [1.3320627795, 1.3572513884] | 17.57427114% | 14.62994278% |

The tune point thresholds with margin are 1.2771884703 at L3 and 1.2531010917 at L5. The other checks require a tune lower bound above 1.2 and a development lower bound at least 1.22. The x margin compares with the P3-inclusive C1 fitted baseline and holds exact costs at the C1 inputs. The projection of each arm uses its measured exact endpoints. All 275 tune and 3,600 development shapes fall inside the 64–124 AO and 376–761 auxiliary envelope with orbital shells through d and auxiliary shells through g. The uncovered stream-cost weight is zero at both levels. [Projection](projection.json) · [Per-configuration shape inventory](envelope.json.gz) · [CPU null fixture](projection-null-qz.txt)

## Whole endpoints

The deciding cold E+F comparison directly paired Automatic with both-packed plus F3 and F4. The means of the paired medians were 249.086 ms fitted and 98.656 ms exact at L3, and 255.997 ms fitted and 93.558 ms exact at L5. Mean all-on endpoint medians were 0.920629 s fitted and 2.289812 s exact at L3, and 1.367393 s fitted and 2.770295 s exact at L5. The direct all-on fitted saving exceeded the spread on all eight fitted controls at both levels. [All comparisons](MEASUREMENTS.md) · [Per-configuration pairs](PAIRS.tsv) · [Trial summaries](summary.json.gz)

F4 alone on both-packed saved 34.147 ms fitted at L3 and 35.030 ms at L5, with 7 of 8 cases above the spread at each level. F3 alone saved 6.067 and 9.134 ms and exceeded the spread in 0 of 8 and 1 of 8 fitted cases. The observed all-on fitted saving was 6.313 ms below the sum of the individual savings at L3 and 5.256 ms below it at L5. On exact cases the corresponding signed deviations were +0.840 ms and −1.138 ms. The additivity comparison is a cross-check. The directly measured all-on endpoints supply the decision. [Paired timing, spreads and additivity](projection.json)

The raw readback verified 788 pairs and 1,618 commands. Launch order alternated and the flags, cap checks, route, convergence and physical Fock counts matched each paired receipt. The largest all-on candidate agreement errors were 6.24584118e-9 Eh on the fitted controls and 5.10247445e-6 Eh/Bohr on the exact controls. Against its paired Automatic, the largest energy and force differences were 2.33058017e-12 Eh and 5.50948176e-11 Eh/Bohr. The caps are 4e-8 Eh and 5e-5 Eh/Bohr. [Raw-journal verification](paired-readback.json) · [Agreement by comparison, level and route](plain-numerics.json)

## Engagement and force work

The per-owner traces qualify both-packed on all 21 controls at each level on the merged #3575 guard set. The early-refused erf fit never materialized fitted values. The full-range owner packed and the exact correction retained its native replay and force route. F3 batched the spectral W products on every fitted control. Its all-Q and full-rank dense variants are absent from this stack. F4 enlarged the derivative panels on every fitted control and left the rank and response decision intact. [Engagement](engagement.json.gz) · [Combined engagement](stack-engagement.json.gz) · [Source review](../../prototype-both-packed-stack/DESIGN.md)

The F4 census gives 162→30, 246→48, 246→48, 300→60, 264→48, 318→60, 318→60 and 318→60 erf shell launches in the order of the eight fitted controls. Both levels and the combined stack gave the same counts. The combined stack ran 15 strided-batched W GEMMs over 4,994 auxiliary slices at each level. The squeezed frame-9 case requested 512 columns, retried twice and executed 128 with a 42,373,376-byte response workspace. [Launch and profile tables](MEASUREMENTS.md) · [Combined W batches](all-on-w-batches.txt) · [Bounded retry](initial-engagement/f4-bounded-retry.json)

Maximum sampled memory for the fitted stack was 2,351,955,968 bytes at L3 and 2,372,927,488 bytes at L5. Exact-route maxima were 16,123,953,152 and 16,151,216,128 bytes. The spectral response workspace spanned 18,425,856–88,897,760 bytes on the fitted controls. The receipt separates sampled device occupancy from the per-owner value and response quotes. [Memory and quotes](memory-sample-qz.json)

Each F5 switch engaged on all 42 DF endpoints. Energy and SCF history were bit-equal, and each switch failed the force bit check. The Direct grid-order and lazy-core checks also failed bit identity at both grids on frames 1941 and 9. The plain runs had force differences in all 1,366 same-setting repeat comparisons, up to 1.77635684e-13 Eh/Bohr, with bit-equal energy and SCF history in those comparisons. F5 remains excluded under its bit rule. Its standalone E+F timing comparison was therefore ineligible. [F5 bit checks](f5-bits-summary.json) · [Same-setting repeats](paired-readback.json)

On untimed frame 9, preparation took 311.354691 ms at L3 and 353.011751 ms at L5. SCF rose from 606.619024 to 1,371.816560 ms, with XC rising from 34.314717 to 89.333083 ms per build. The full-range and erf response slots and unassigned endpoint work are reported separately in the profile. These are trace intervals. [Profile table](MEASUREMENTS.md) · [Per-build source values](profile.json)

## Provenance and checkpoint

The binary came from `de081a8dd0d264ed9f81bd8c02c4eb464ae15355` on `562716ab8c0b1391e2635f29cf337a8d514c9e1d` with #3575 and without #3577. The AOT audit and readback passed. The library SHA-256 was `40d10a47a989e5254cf10745c207c1d0e21893fd35e5ecabcbc0925828aef340` and the native identity was `3e40f0a474dfca33c3b232acf65c9a4fab3e4b57f94ec216d2f8c6d1e8c1ecb0`. The build receipt includes both sccache reports. [Build](../both-packed-stack-build/build.json) · [Cache before](../both-packed-stack-build/cache-before.txt) · [Cache after](../both-packed-stack-build/cache-after.txt)

The initial engagement completed the individual passes, then exited 1 with `ValueError: bit identity failed for forces: {'energy_abs': 0.0, 'force_component_abs': 9.414691248821327e-14}` because the driver applied the F5 bit test to a stack with every F5 switch excluded. The continuation reused the original individual results and the unchanged binary, and completed combined engagement, trace profiling and plain timing. A CPU-only trace reduction initially reported `KeyError: 'ks_jk'` and was corrected against the existing archive. [Initial exception](initial-engagement/error.txt) · [CPU trace readback](profile-readback-qz.txt)

Addendum 8 used 2.9402777778 H100 card-hours. Round 2 used 8.1158333333. The 15:56:07Z notebook status on qb-prod-gpu100 corresponds to 9:03:50 since the actual container start, leaving 8:56:10 before reclaim. [Itemized windows](CARD-HOURS.md)

njzjz-bot merged #3577 as `131b236d44875470093bf57a498af0f858dbfec0`. The production storage policy is still at the review checkpoint. The W/N scope, prepared untimed collector, metric and force evidence, and final-route counters are in the scope record. [#3577 merge receipt](../d1-reviewed/merged-pr-3577.json) · [Storage scope](STORAGE-SCOPE.md)
