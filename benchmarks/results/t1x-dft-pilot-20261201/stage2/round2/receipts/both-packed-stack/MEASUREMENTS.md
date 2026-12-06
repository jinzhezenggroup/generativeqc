## Paired cold endpoints

Each row uses the indicated comparison's own alternating pairs. Values are means over per-case medians or spreads. “Resolved” counts cases whose absolute paired saving exceeds that case's repeat spread, in either direction. The true comparison for all-on is Automatic versus the measured stack.

| Level | Candidate | Route | n | Incumbent s | Candidate s | Paired saving ms | Mean spread ms | Resolved | Trials |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L3 | both | fitted | 8 | 1.174761073 | 0.957698303 | 215.184764 | 32.144684 | 8 | 24 |
| L3 | both | exact | 13 | 2.387988270 | 2.295835390 | 95.347396 | 48.901585 | 13 | 39 |
| L3 | both-f3 | fitted | 8 | 0.960828458 | 0.954297941 | 6.067228 | 40.651700 | 0 | 56 |
| L3 | both-f3 | exact | 13 | 2.293954499 | 2.288535865 | 6.528069 | 73.961526 | 1 | 87 |
| L3 | both-f4 | fitted | 8 | 0.958233343 | 0.922951639 | 34.146915 | 29.020218 | 7 | 28 |
| L3 | both-f4 | exact | 13 | 2.289083435 | 2.292099018 | -4.060190 | 68.231148 | 0 | 91 |
| L3 | all-on | fitted | 8 | 1.171588897 | 0.920629092 | 249.086297 | 23.769059 | 8 | 24 |
| L3 | all-on | exact | 13 | 2.388272155 | 2.289812073 | 98.655577 | 56.557103 | 11 | 47 |
| L5 | both | fitted | 8 | 1.625230778 | 1.402899824 | 217.087975 | 42.010537 | 8 | 24 |
| L5 | both | exact | 13 | 2.866917222 | 2.768238716 | 97.199741 | 47.946459 | 10 | 51 |
| L5 | both-f3 | fitted | 8 | 1.407792435 | 1.398542513 | 9.134394 | 41.910701 | 1 | 52 |
| L5 | both-f3 | exact | 13 | 2.770488361 | 2.771113492 | -2.246506 | 69.023794 | 1 | 87 |
| L5 | both-f4 | fitted | 8 | 1.409503970 | 1.369463847 | 35.029958 | 33.149148 | 7 | 31 |
| L5 | both-f4 | exact | 13 | 2.776120324 | 2.777593444 | -0.257010 | 60.328919 | 3 | 79 |
| L5 | all-on | fitted | 8 | 1.622937293 | 1.367392900 | 255.996575 | 11.720309 | 8 | 24 |
| L5 | all-on | exact | 13 | 2.862596714 | 2.770294690 | 93.558446 | 85.087525 | 12 | 44 |

## Calibrated projections

Relative applies the mean paired saving fraction per bin to the stream cost. Absolute subtracts paired seconds per bin. Both use the measured exact endpoints. For the incremental arms, the relative projection composes the two paired effects per case and the absolute sensitivity adds them per case. The measured all-on pairs stand on their own.

| Level | Arm | Calibration | Tune point | Tune lower | Development point | Development 95% interval | x (%) | Passed criteria | Margin |
| --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: | --- |
| L3 | automatic | relative | 1.1344949939 | 1.0828877490 | 1.1048954465 | [1.0911809047, 1.1184665521] | -2.02887093 | 0/3 | miss |
| L3 | automatic | absolute | 1.1344949939 | 1.0828877490 | 1.1048954465 | [1.0911809047, 1.1184665521] | -2.02887093 | 0/3 | miss |
| L3 | both | relative | 1.3595498869 | 1.2977050799 | 1.3164334072 | [1.2982942321, 1.3343888364] | 14.94628748 | 3/3 | pass |
| L3 | both | absolute | 1.5017408089 | 1.4334278537 | 1.4476928136 | [1.4233124939, 1.4720072999] | 23.06211751 | 3/3 | pass |
| L3 | both-f3 | relative | 1.3721761314 | 1.3097569669 | 1.3282897090 | [1.3098992823, 1.3465240892] | 15.73019171 | 3/3 | pass |
| L3 | both-f3 | absolute | 1.5265454544 | 1.4571041563 | 1.4707064221 | [1.4455152296, 1.4958792851] | 24.31820291 | 3/3 | pass |
| L3 | both-f4 | relative | 1.4155220301 | 1.3511310963 | 1.3681415328 | [1.3488428071, 1.3873297201] | 18.32978571 | 3/3 | pass |
| L3 | both-f4 | absolute | 1.6028855735 | 1.5299716261 | 1.5402801793 | [1.5124018207, 1.5680954217] | 27.95293320 | 3/3 | pass |
| L3 | all-on | relative | 1.4179218440 | 1.3534217446 | 1.3705534543 | [1.3513308031, 1.3896157609] | 18.46887007 | 3/3 | pass |
| L3 | all-on | absolute | 1.6051733870 | 1.5321553688 | 1.5426059180 | [1.5146513162, 1.5704693449] | 28.05630357 | 3/3 | pass |
| L5 | automatic | relative | 1.1186549193 | 1.0886259952 | 1.1003156002 | [1.0926264065, 1.1080218060] | -1.26690079 | 0/3 | miss |
| L5 | automatic | absolute | 1.1186549193 | 1.0886259952 | 1.1003156002 | [1.0926264065, 1.1080218060] | -1.26690079 | 0/3 | miss |
| L5 | both | relative | 1.2714673936 | 1.2373364054 | 1.2469777327 | [1.2372675710, 1.2566536546] | 10.93273058 | 3/3 | miss |
| L5 | both | absolute | 1.3222594372 | 1.2867649986 | 1.2952530843 | [1.2838379894, 1.3066622324] | 14.31784065 | 3/3 | miss |
| L5 | both-f3 | relative | 1.2807999322 | 1.2464184234 | 1.2557735627 | [1.2458928411, 1.2656072476] | 11.58306407 | 3/3 | miss |
| L5 | both-f3 | absolute | 1.3349895648 | 1.2991534015 | 1.3072486024 | [1.2955496977, 1.3189589494] | 15.13309638 | 3/3 | pass |
| L5 | both-f4 | relative | 1.3063692975 | 1.2713014103 | 1.2799126290 | [1.2696604904, 1.2901698357] | 13.32662113 | 3/3 | miss |
| L5 | both-f4 | absolute | 1.3699399802 | 1.3331656157 | 1.3401954699 | [1.3276562979, 1.3527087872] | 17.30043173 | 3/3 | pass |
| L5 | all-on | relative | 1.3106425513 | 1.2754599538 | 1.2840666432 | [1.2737296457, 1.2943994015] | 13.60907420 | 3/3 | miss |
| L5 | all-on | absolute | 1.3745389583 | 1.3376411398 | 1.3446558798 | [1.3320627795, 1.3572513884] | 17.57427114 | 3/3 | pass |

[Paired projection and checks](projection.json)

## Packed erf derivative census

All launch counts come from the clipped auxiliary views in the generated class dispatcher. The engagement JSON carries individual angular classes, the fitted and exact decisions, value and force work and peak device samples.

| Level | Fitted frame | Metric rank / auxiliaries | Both tile | F4 tile | Both launches | F4 launches | All-on launches | F3 batches / slices |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L3 | C2H4O2/rxn1312:1065 | 237 / 376 | 64 | 376 | 162 | 30 | 30 | 6 / 376 |
| L3 | C2H4N2O2/rxn0874:1015 | 274 / 530 | 64 | 512 | 246 | 48 | 48 | 9 / 530 |
| L3 | C3H6N2O/rxn2011:1051 | 308 / 564 | 64 | 512 | 246 | 48 | 48 | 9 / 564 |
| L3 | C3H7N3O/rxn6577:110 | 342 / 659 | 64 | 512 | 300 | 60 | 60 | 11 / 659 |
| L3 | C4H10O2/rxn1024:1019 | 353 / 634 | 64 | 512 | 264 | 48 | 48 | 10 / 634 |
| L3 | C5H12O2/rxn6065:103 | 402 / 745 | 64 | 512 | 318 | 60 | 60 | 12 / 745 |
| L3 | C6H12O/rxn5941:0 | 409 / 743 | 64 | 512 | 318 | 60 | 60 | 12 / 743 |
| L3 | C6H12O/rxn5941:9 | 428 / 743 | 64 | 512 | 318 | 60 | 60 | 12 / 743 |
| L5 | C2H4O2/rxn1312:1065 | 237 / 376 | 64 | 376 | 162 | 30 | 30 | 6 / 376 |
| L5 | C2H4N2O2/rxn0874:1015 | 274 / 530 | 64 | 512 | 246 | 48 | 48 | 9 / 530 |
| L5 | C3H6N2O/rxn2011:1051 | 308 / 564 | 64 | 512 | 246 | 48 | 48 | 9 / 564 |
| L5 | C3H7N3O/rxn6577:110 | 342 / 659 | 64 | 512 | 300 | 60 | 60 | 11 / 659 |
| L5 | C4H10O2/rxn1024:1019 | 353 / 634 | 64 | 512 | 264 | 48 | 48 | 10 / 634 |
| L5 | C5H12O2/rxn6065:103 | 402 / 745 | 64 | 512 | 318 | 60 | 60 | 12 / 745 |
| L5 | C6H12O/rxn5941:0 | 409 / 743 | 64 | 512 | 318 | 60 | 60 | 12 / 743 |
| L5 | C6H12O/rxn5941:9 | 428 / 743 | 64 | 512 | 318 | 60 | 60 | 12 / 743 |

## Untimed traced endpoint on frame 9

The native preparation and SCF/force scopes are host completion intervals, including trace overhead. J, K and XC are nested SCF intervals. Their action intervals need not sum to the SCF time. The residual excludes the outer preparation, SCF and force scopes.

| Level | Points | Builds | Endpoint ms | Prepare ms | SCF ms | J+K/build ms | J/build ms | K full/build ms | K erf/build ms | XC/build ms | Force full ms | Force erf ms | Other force ms | Residual ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L3 | 216486 | 14 | 1500.151188 | 311.354691 | 606.619024 | 2.945259 | 0.696899 | 0.946663 | 1.100207 | 34.314717 | 182.049520 | 182.246945 | 148.081180 | 69.799828 |
| L5 | 583326 | 14 | 2383.861851 | 353.011751 | 1371.816560 | 2.733712 | 0.682447 | 0.943308 | 0.913571 | 89.333083 | 176.146139 | 177.566993 | 240.708894 | 64.611514 |
