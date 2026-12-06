# Per-owner packed-single qualification

**Checkpoint decision. No arm qualifies under the primary relative calibration.** Packing both owners passes all three modeled criteria at both levels. At L5 its equivalent fitted saving is 11.28167597% against the required 14.62994278%. Absolute sensitivity gives 14.73103322% at L5. The difference concerns the separate margin. The two conventions agree on all three projection criteria for the both arm. The smaller arms disagree on some L3 projection criteria and miss L5 under both conventions. The conditional tune-only stream check does not trigger.

The cohort contains eight fitted and 13 exact controls at each of L3 and L5. The input validator accepts only counted tune or development configurations and verifies the coordinate hashes. Each alternative has its own alternating Automatic pairs on the same binary. Three to seven pairs per case were retained. A case whose saving was at or below its repeat spread receives no individual resolved speedup claim. The mean of the paired medians and the mean of each arm's endpoint medians describe different summaries.

The raw archive SHA-256 passed and qz read back 504 timed pairs from 1,218 commands. The command census includes the separate engagement and operator-matched oracle runs. Each recorded route, convergence flag, iteration and physical Fock count matches its paired journal entry. These fields also match across the two sides of each pair. All plain endpoints passed the frozen gates. The raw configuration hash and per-arm maximum differences against Automatic are in [raw-readback.json](raw-readback.json).

## Cold E+F measurements

Source [adjudication.json](adjudication.json). Each candidate's paired Automatic medians come from the same alternating group. The Automatic row pools those groups. [PAIRS.tsv](PAIRS.tsv) gives every configuration, signed paired saving, repeat spread and count.

| Level | Arm | Route | n | Automatic mean s | Candidate mean s | Mean paired saving ms | Mean spread ms | Above spread | Peak sample bytes |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L3 | automatic | fitted | 8 | 1.169425809 | 1.169425809 | 0.000000 | 0.000000 | 0 | 2513436672 |
| L3 | automatic | exact | 13 | 2.382310513 | 2.382310513 | 0.000000 | 0.000000 | 0 | 16157507584 |
| L3 | erf-only | fitted | 8 | 1.169929618 | 1.050377739 | 117.816294 | 12.815886 | 8 | 2484076544 |
| L3 | erf-only | exact | 13 | 2.385776644 | 2.390495383 | -8.351645 | 58.889279 | 0 | 16157507584 |
| L3 | full-only | fitted | 8 | 1.172439934 | 1.079854359 | 88.072605 | 25.111914 | 8 | 2362441728 |
| L3 | full-only | exact | 13 | 2.380761677 | 2.283107226 | 99.813746 | 48.119775 | 10 | 16123953152 |
| L3 | both | fitted | 8 | 1.169886703 | 0.953642703 | 216.885557 | 13.423428 | 8 | 2335178752 |
| L3 | both | exact | 13 | 2.377684656 | 2.286615284 | 94.840116 | 26.698833 | 12 | 16123953152 |
| L5 | automatic | fitted | 8 | 1.623665376 | 1.623665376 | 0.000000 | 0.000000 | 0 | 2542796800 |
| L5 | automatic | exact | 13 | 2.862411792 | 2.862411792 | 0.000000 | 0.000000 | 0 | 16184770560 |
| L5 | erf-only | fitted | 8 | 1.627328037 | 1.501161792 | 123.755754 | 42.769567 | 8 | 2509242368 |
| L5 | erf-only | exact | 13 | 2.862355089 | 2.864957888 | -1.321956 | 80.923336 | 0 | 16184770560 |
| L5 | full-only | fitted | 8 | 1.626070828 | 1.540067068 | 84.864225 | 31.079284 | 7 | 2509242368 |
| L5 | full-only | exact | 13 | 2.863647853 | 2.767035551 | 100.948706 | 37.274051 | 12 | 16151216128 |
| L5 | both | fitted | 8 | 1.620892058 | 1.404737930 | 216.090743 | 33.260962 | 8 | 2356150272 |
| L5 | both | exact | 13 | 2.859001984 | 2.771431264 | 91.949498 | 50.403558 | 12 | 16151216128 |

Additivity uses differences of paired savings on the same case, then averages over the role. The deviations are on the scale of the repeat spread. The projections use the measured both endpoint directly.

| Level | Route | erf-only ms | full-only ms | Both ms | Both minus the sum ms |
| --- | --- | ---: | ---: | ---: | ---: |
| L3 | fitted | 117.816294 | 88.072605 | 216.885557 | 10.996658 |
| L3 | exact | -8.351645 | 99.813746 | 94.840116 | 3.378015 |
| L5 | fitted | 123.755754 | 84.864225 | 216.090743 | 7.470764 |
| L5 | exact | -1.321956 | 100.948706 | 91.949498 | -7.677253 |

## Calibrated projections

Relative uses the mean per-bin paired fraction and applies it to the original stream costs. Absolute subtracts the mean paired seconds per bin. Each convention uses the measured cold exact costs, including tune frame 1941, and the review-1 bootstrap. The fitted credit replaces the earlier P3 panel credit and excludes F1. Equivalent x holds the exact costs at the C1 inputs and compares with the P3-inclusive baseline. The criteria are tune lower > 1.2, tune point ≥ 1.2771884703 at L3 / 1.2531010917 at L5, and development lower ≥ 1.22. The separate x margins are 14.15639297% and 14.62994278%. All arms satisfy the exact-endpoint spread check.

| Level | Arm | Calibration | Tune point | Tune lower | Development point | Development 95% interval | x (%) | Criteria passed out of 3 | Margin |
| --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: | --- |
| L3 | automatic | relative | 1.1345078862 | 1.0829000548 | 1.1050226612 | [1.0913285678, 1.1185850602] | -2.02887093 | 0 | miss |
| L3 | automatic | absolute | 1.1345078862 | 1.0829000548 | 1.1050226612 | [1.0913285678, 1.1185850602] | -2.02887093 | 0 | miss |
| L3 | erf-only | relative | 1.2471110112 | 1.1903809562 | 1.2097922364 | [1.1937402448, 1.2256849728] | 7.24199540 | 0 | miss |
| L3 | erf-only | absolute | 1.3096076769 | 1.2500347000 | 1.2678577469 | [1.2493169360, 1.2863386731] | 11.70124441 | 3 | miss |
| L3 | full-only | relative | 1.2215850214 | 1.1660161227 | 1.1884079525 | [1.1732841189, 1.2034251693] | 5.25840589 | 0 | miss |
| L3 | full-only | absolute | 1.2684283041 | 1.2107285430 | 1.2322181724 | [1.2152527477, 1.2490578204] | 8.78137554 | 1 | miss |
| L3 | both | relative | 1.3641430739 | 1.3020893266 | 1.3209401723 | [1.3027853601, 1.3389094498] | 15.23033415 | 3 | pass |
| L3 | both | absolute | 1.5089608413 | 1.4403194528 | 1.4546623655 | [1.4300539824, 1.4791749888] | 23.42884846 | 3 | pass |
| L5 | automatic | relative | 1.1186844619 | 1.0886547448 | 1.1003829733 | [1.0927054372, 1.1080645407] | -1.26690079 | 0 | miss |
| L5 | automatic | absolute | 1.1186844619 | 1.0886547448 | 1.1003829733 | [1.0927054372, 1.1080645407] | -1.26690079 | 0 | miss |
| L5 | erf-only | relative | 1.1984511401 | 1.1662801840 | 1.1763010188 | [1.1674840989, 1.1850938625] | 5.50435471 | 0 | miss |
| L5 | erf-only | absolute | 1.2235150526 | 1.1906712863 | 1.2001625618 | [1.1905055094, 1.2097351010] | 7.41571997 | 0 | miss |
| L5 | full-only | relative | 1.1760170262 | 1.1444482864 | 1.1563710794 | [1.1481845882, 1.1645597884] | 3.68014400 | 0 | miss |
| L5 | full-only | absolute | 1.1932801918 | 1.1612480435 | 1.1728823108 | [1.1640926650, 1.1815781911] | 5.05255371 | 0 | miss |
| L5 | both | relative | 1.2763267479 | 1.2420653163 | 1.2516665498 | [1.2419029430, 1.2614354358] | 11.28167597 | 3 | miss |
| L5 | both | absolute | 1.3285465897 | 1.2928833802 | 1.3013024714 | [1.2897463941, 1.3128607262] | 14.73103322 | 3 | pass |

The JSON retains all six relative fitted fractions, absolute fitted offsets, stream bin costs, cold exact bin means and the 1941 endpoint for each arm. Individual criterion flags are retained alongside the table values.

## Engagement and numerics

The separate engagement journal covers all 168 arm/level/control combinations. The full-range owner is full rank on all controls. Fitted erf ranks run from 237 to 428 across 376 to 745 auxiliaries and all pass the response guard. Refused erf ranks run from 249 to 419 across 431 to 761 auxiliaries. All thirteen refusers per level decide before erf materialization and execute the resident exact erf correction and force. Storage enums and packed generation counts are in the [compressed engagement journal](engagement.json.gz).

| Arm | Full/erf requested enums | Packed fitted full/erf owners per level | Packed exact full/erf owners per level |
| --- | --- | --- | --- |
| automatic | 0/0 | 0/0 | 0/0 |
| erf-only | 0/2 | 0/8 | 0/0 |
| full-only | 2/0 | 8/0 | 13/0 |
| both | 2/2 | 8/8 | 13/0 |

The selected storage enums were actually exercised whenever the corresponding owner materialized. The exact arms publish the planned erf enum in the diagnostic even when the response refuses its tensor. For each packed materialization, the readback below compares the recorded pair count with n(n+1)/2 and the trace includes positive raw-generation calls.

| Arm | Route | Packed full pairs and generation calls | Packed erf pairs and generation calls |
| --- | --- | --- | --- |
| erf-only | fitted | — | 2080–7503 / 2–3 |
| erf-only | exact | — | — |
| full-only | fitted | 2080–7503 / 2–3 | — |
| full-only | exact | 2926–7750 / 2–3 | — |
| both | fitted | 2080–7503 / 2–3 | 2080–7503 / 2–3 |
| both | exact | 2926–7750 / 2–3 | — |

- L3. Maximum over both roles and all arms is 6.24595486e-09 Eh and 5.10247544e-06 Eh/Bohr against the matched analytic oracle.
- L5. Maximum over both roles and all arms is 6.24515906e-09 Eh and 5.06518542e-06 Eh/Bohr against the matched analytic oracle.

Every arm cleared 4e-8 Eh and 5e-5 Eh/Bohr. Independent GPU4PySCF gradients include grid response. Fitted controls use the DF oracle. Refused controls use the mixed oracle with exact erf. The packed fitted control `t1x:C2H4O2/rxn1312:1065` gives the following direct example.

- L3. Both packed owners give maximum |ΔE| 6.24595486e-09 Eh and max |ΔF| 3.64760092e-06 Eh/Bohr.
- L5. Both packed owners give maximum |ΔE| 6.24510221e-09 Eh and max |ΔF| 3.66032258e-06 Eh/Bohr.

The relative metric cutoff and eigen-based retained rank are unchanged. See the [scope audit](../packed-storage-scope/SCOPE.md) for the source paths, the independent derivative fixture and the printed DF cohorts a storage rule could reach. F3's spectral W batching and F4's capacity-driven tile can engage on packed erf. F3's all-Q projection still requires the dense-owner F1 lease. F5(b,c) can apply to fitting and Direct preparation. Their GPU qualification remains held pending review.

## Build and windows

The [loaded native receipt](native.json) gives the full revision, library SHA-256 and native identity. The diagnostic parent is `0d1f7ea8c`, the pinned #3575 head used by PS‑1. The launch verified worker `8619baf3…`. The merged #3575 additionally guards an explicit caller budget, spherical basis and ECP. Any combined build qualification checks engagement again on the merged code.

[CARD-HOURS.md](CARD-HOURS.md) itemizes Round 2. The per-owner split used 6,303 s on qb-prod-gpu100. The [platform receipt](notebook-checkpoint.txt) shows 5h 43m of separate notebook uptime.

#3575 is merged. #3577 stays a draft with recomputation, green checks and the requested bot review. The replay fallback stays parked. The storage decision remains at Claude's checkpoint.
